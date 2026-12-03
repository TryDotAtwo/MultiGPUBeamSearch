# Submit a prepared permutation search on Linux

The wheel includes `beam-runner`. Locate it with
`multigpubeamsearch.rust_control.worker_executable()` and invoke it from the shell.

```sh
"$BEAM_RUNNER" search --job /absolute/path/to/prepared.json
```

This entry point runs one local rank group from an already prepared job. Use
the same graph, native library, runtime build, and search environment that you
would pass to a Rust-backed `NativeSession`. The job provides trusted build
artifacts and loader settings. Jobs emitted by `prepare_search_job` bind the
Rust worker and the native library to the hashes in `identity.runtime_build`.
Each rank verifies the image it will load before calling the native ABI.
The Rust launcher verifies the prepared model files and their loader paths
before creating the result directory. The model binding assumes the private
snapshot stays immutable throughout the invocation. Older version 1 jobs
keep their existing loader behavior. Python model export
and calibration remain available through the existing preparation API.

The job uses a JSON object with the following fields.

| Field | Value |
| --- | --- |
| `version` | `1` |
| `identity` | Session identity from `rust_control.build_session_identity(...)`, decoded as an object |
| `native_library` | Absolute path to the prepared CUDA/C++ shared library |
| `environment` | Native runner environment as a string-to-string object, including the prepared puzzle and model paths and applicable loader settings |
| `requested_beam` | The exact width or `"max"`. In either case `identity.beam_width` supplies the admitted effective width |
| `run_dir` | Absolute path to a new directory inside an existing parent. The ranks use it as their working directory |
| `start_state` | The starting permutation as an array of integers |
| `timeout_ms` | Positive search timeout in milliseconds |

Use absolute paths for puzzle data, weights, and any additional prepared
files in `environment`. The CLI maps `identity.devices` through the original
visibility mask in `identity.cuda_visible_devices`, sets the device order
from that identity, and reserves a job-specific NCCL rendezvous path.

The command prints one Rust search-outcome JSON object to stdout after closing
the rank group. A search that starts ranks also saves that outcome as
`native-outcome.json` in the run directory. A solved start or zero-depth job
returns immediately without loading the native library or creating the run
directory. SIGINT and SIGTERM interrupt the
session and trigger rank shutdown. For external multi-node scheduler
assignment, use [the cluster entry points](CLUSTER.md).
