use beam_runtime::{prepared_job::PreparedJob, search_session::SearchSession};
use signal_hook::consts::{SIGINT, SIGTERM};
use std::{
    env,
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
};

const USAGE: &str = "Usage: beam-runner search --job PREPARED.json";

pub fn run(args: &[String]) -> Result<i32, Box<dyn std::error::Error>> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{USAGE}");
        return Ok(0);
    }
    let [flag, path] = args else {
        return Err(USAGE.into());
    };
    if flag != "--job" {
        return Err(USAGE.into());
    }
    let mut session = SearchSession::new();
    let signal = Arc::new(AtomicUsize::new(0));
    for kind in [SIGINT, SIGTERM] {
        signal_hook::flag::register_usize(kind, Arc::clone(&signal), kind as usize)?;
        signal_hook::flag::register(kind, session.cancellation())?;
    }
    let result = PreparedJob::read(Path::new(path))?.run(&mut session, &env::current_exe()?);
    let closed = session.close();
    let received = signal.load(Ordering::Acquire);
    // Successful publication wins over a signal received during rank cleanup.
    if result.is_err() && received != 0 {
        eprintln!("beam_runtime_error=prepared search interrupted by signal {received}");
        return Ok(128 + received as i32);
    }
    let outcome = result?;
    closed?;
    println!("{}", serde_json::to_string(&outcome)?);
    Ok(0)
}
