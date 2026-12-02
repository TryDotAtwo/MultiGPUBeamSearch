use beam_runtime::cluster::{run_from_cwd, run_job_from_cwd, Request};
use signal_hook::consts::{SIGINT, SIGTERM};
use std::{
    env,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
};

const USAGE: &str = "Usage: beam-runner cluster-rank --shared-dir DIR [--run-id ID] \
                     [--timeout SECONDS] (--job FILE | -- NATIVE_COMMAND [ARGS...])";

pub fn run(args: &[String]) -> Result<i32, Box<dyn std::error::Error>> {
    if matches!(args, [flag] if flag == "--help" || flag == "-h") {
        println!("{USAGE}");
        return Ok(0);
    }
    let separator = args.iter().position(|arg| arg == "--");
    let mut options = args[..separator.unwrap_or(args.len())]
        .iter()
        .map(String::as_str);
    let command = separator.map_or_else(Vec::new, |index| args[index + 1..].to_vec());
    let mut job = None;
    let mut shared_dir = None;
    let mut run_id = None;
    let mut timeout = 3600.0;
    while let Some(option) = options.next() {
        let (key, inline) = option
            .split_once('=')
            .map_or((option, None), |(key, value)| (key, Some(value)));
        let value = inline
            .or_else(|| options.next().filter(|value| !value.starts_with("--")))
            .ok_or_else(|| format!("missing value for {key}"))?;
        match key {
            "--job" => job = Some(PathBuf::from(value)),
            "--shared-dir" => shared_dir = Some(PathBuf::from(value)),
            "--run-id" => run_id = Some(value.to_owned()),
            "--timeout" => timeout = value.parse()?,
            "--local-rank" | "--local_rank" => {
                // Scheduler metadata stays authoritative, as in the Python entry point.
                value.parse::<i64>()?;
            }
            _ => return Err(format!("unknown cluster-rank option {key}").into()),
        }
    }
    if job.is_some() == separator.is_some() {
        return Err(USAGE.into());
    }
    let request = Request {
        command,
        executable: None,
        shared_dir: shared_dir.ok_or("cluster-rank requires --shared-dir")?,
        run_id,
        timeout,
        environment: env::vars_os()
            .map(|(key, value)| {
                let key = key.into_string().map_err(|_| "invalid UTF-8 environment key")?;
                let value = value
                    .into_string()
                    .map_err(|_| format!("environment variable {key} is not valid UTF-8"))?;
                Ok::<_, Box<dyn std::error::Error>>((key, value))
            })
            .collect::<Result<_, _>>()?,
    };
    let cancel = Arc::new(AtomicBool::new(false));
    let signal = Arc::new(AtomicUsize::new(0));
    for kind in [SIGINT, SIGTERM] {
        signal_hook::flag::register_usize(kind, Arc::clone(&signal), kind as usize)?;
        signal_hook::flag::register(kind, Arc::clone(&cancel))?;
    }
    let caller_dir = env::current_dir()?;
    let result = match job {
        Some(path) => run_job_from_cwd(request, &path, &caller_dir, &cancel),
        None => run_from_cwd(request, &caller_dir, &cancel),
    };
    match result {
        Ok(directory) => {
            println!("{}", directory.display());
            Ok(0)
        }
        Err(error) => {
            let received = signal.load(Ordering::Acquire);
            if received == 0 {
                return Err(error.into());
            }
            eprintln!("beam_runtime_error={error}");
            Ok(128 + received as i32)
        }
    }
}
