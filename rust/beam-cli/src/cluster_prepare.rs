use beam_runtime::cluster::prepare_cluster_job;
use std::{env, path::Path};

const USAGE: &str = "Usage: multigpubeamsearch cluster-prepare --spec PATHS.json --output JOB.json";

pub fn run(args: &[String]) -> Result<i32, Box<dyn std::error::Error>> {
    let (spec, output) = match args {
        [flag] if flag == "--help" || flag == "-h" => {
            println!("{USAGE}");
            return Ok(0);
        }
        [first, spec, second, output] if first == "--spec" && second == "--output" => (spec, output),
        [first, output, second, spec] if first == "--output" && second == "--spec" => (spec, output),
        _ => return Err(USAGE.into()),
    };
    prepare_cluster_job(Path::new(spec), Path::new(output), &env::current_dir()?)?;
    Ok(0)
}
