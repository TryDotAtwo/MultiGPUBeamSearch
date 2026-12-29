# Native search across GPU nodes

Run one Linux process per assigned GPU with CayleyPy or the external worker. The
workers start a single native NCCL search with one global beam. The maximum
world size is 128, matching the fixed arrays used by the native final exchange.

Install the package from the same revision on every node. Use a native
`production_runner` built for the graph shape, executor, and compute
architectures on the participating nodes. Provide the same generators, center,
input states, and model to every rank. A small directory on a filesystem
mounted at the **same path on all nodes** carries the NCCL bootstrap ID and
worker logs. The actual candidate exchange uses NCCL.

## Scheduled CayleyPy

Run the same script on every assigned process under torchrun or srun.
Each process supplies the same graph, predictor and request. For example,
given an existing graph, predictor and start state, use

```python
from multigpubeamsearch import NativeOptions, beam_search

options = NativeOptions(cluster_shared_dir="/shared/search/runs")
result = beam_search(graph, backend="auto", native_options=options,
                     predictor=predictor, start_state=start,
                     beam_width="max", max_steps=20, return_path=True)
if result.native_metadata.get("cluster", {}).get("rank") == 0:
    print(result.path, result.native_metadata["effective_beam_width"])
```

Use a numeric global width for fixed K. The scheduler supplies GPU
assignments. With multiple visible devices each process selects its
node-local ordinal. The native child sees just that device. Leave
`devices` and `num_gpus` unset unless checking the local assignment and
global world size respectively. Use a fresh `cluster_run_id` if the
scheduler provides no unique job ID. Every rank must make the same
sequence of calls, including calls answered by a graph invariant.
The adapter reserves one subdirectory per call and scheduler attempt.
An exception marks that attempt failed. Keep scheduler peer termination
enabled for crashes before a rank has registered.

The shared directory carries small request and terminal records plus
the existing worker logs and NCCL rendezvous. Model files and compiler
caches may be node-local. The backend is selected over all devices and
each rank builds for its local architecture. Native startup checks the
common layout and loaded scorer before the depth loop. Scheduled
`auto` propagates failures to the group. Without a shared directory
the local adapter still refuses a multi-process launch.

The native planner admits fixed K or resolves `max` on the common
memory budget. The latter requires automatic width selection. Local
full-frontier experiments and capacity discovery are unavailable in a
scheduled call. This path does not run independent Python timing trials
per rank. The result includes each rank's placement and elapsed worker
time under `native_metadata["cluster"]` when a worker was needed.
Each rank checks a returned path by replay on its own graph.

## Two nodes with eight GPUs each

This example uses an existing prepared native MLP with its matching runner.
Set these variables on both hosts (or export them before running `srun`).
The puzzle ID, forward depth limit and **global** beam are the three positional
arguments after the runner.

```bash
export RUNNER=/shared/search/bin/production_runner
export BEAM_GENERATOR_PATH=/shared/search/inputs/puzzle_info.json
export BEAM_PUZZLE_INFO_JSON="$BEAM_GENERATOR_PATH"
export BEAM_TEST_CSV=/shared/search/inputs/test.csv
export BEAM_WEIGHT_DIR=/shared/search/weights
export RUNS=/shared/search/runs
```

Inside a two-node Slurm allocation, run the following once. Slurm binds one
visible GPU to each task and terminates the step if any task fails.

```bash
srun --nodes=2 --ntasks=16 --ntasks-per-node=8 --gpus-per-task=1 \
  --kill-on-bad-exit=1 python -m multigpubeamsearch.cluster_worker \
  --shared-dir "$RUNS" --timeout 3600 -- "$RUNNER" 0 20 1000003
```

With torchrun, run this command once on **each** host. Choose one fresh ID and
a reachable address of the first node. Give both agents the same values.

```bash
torchrun --nnodes=2 --nproc-per-node=8 --max-restarts=0 \
  --rdzv-backend=c10d --rdzv-endpoint=gpu-node-01:29400 --rdzv-id=search-001 \
  -m multigpubeamsearch.cluster_worker --shared-dir "$RUNS" --timeout 3600 \
  -- "$RUNNER" 0 20 1000003
```

The module also exports `multigpubeamsearch.run_cluster_rank(command,
shared_dir=..., run_id=..., timeout=...)` for scheduler worker scripts. Keep
the binary's arguments as individual strings. The call returns this rank's
artifact directory on exit code zero. The launcher exit status covers the
whole job. For a custom worker, `scheduler_rank()` returns the communicator
rank, node number, node-local task number, world size and local group size.
Use `rank.cuda_ordinal(torch.cuda.device_count())` to select a CUDA device
inside that task's visible namespace.

An experimental Rust supervisor is available with `--engine rust` before the
command separator, or `engine="rust"` in `run_cluster_rank`. It keeps the same
scheduler placement, shared NCCL ID path, native runner, result directories and
peer-failure marker. The installed PyO3 runtime must include the matching
cluster supervisor. The original Python supervisor remains the default while
the Rust implementation is validated against real multi-node workloads. The
experimental adapter currently requires UTF-8-compatible arguments and
environment values; the original supervisor continues to support the existing
Python/OS representation for other values.

## Inputs, placement, and results

- `RANK` identifies the communicator peer. In a conventional 2×8 block
  assignment, global rank 15 has node-local rank 7. It selects CUDA ordinal 7
  with eight visible devices, or ordinal 0 with a per-task one-GPU mask.
  The worker preserves `CUDA_VISIBLE_DEVICES` and the NCCL network settings.
- The top-k in the example is exactly 1,000,003. Each rank allocates capacity
  for 62,501 frontier states. At startup all ranks exchange their available
  device-memory snapshots, plan using the smallest budget, and check the
  resulting common search and exchange geometry before entering the depth loop.
  The run fails if any rank cannot admit its requested workload.
- The worker sets disk-backed history by default. `BEAM_HISTORY_RAM_BYTES`
  for static-hybrid history is a **per-node** budget split over that node's
  ranks. `BEAM_HISTORY_DISK_BYTES` is a **job-wide** allowance split over all
  ranks. Use absolute job-specific paths for node-local scratch or optional
  native inputs. A history directory on node-local storage is sufficient
  because each rank reconstructs its own history entries.
- Each task writes `launch.json`, `native.log`, and native artifacts under
  `$RUNS/<run-id>/attempt-<restart>/rank-<global-rank>/`. The solving rank's
  native log reports `puzzle_solved=1` and the replayed solution. A failed
  worker writes `FAILED` in the attempt directory. Peers observe that file
  and terminate their native children. `--timeout` bounds each worker's wall
  time. `BEAM_NCCL_RENDEZVOUS_TIMEOUT_SECONDS` sets the native wait for
  rank zero's ID (default 60 seconds).
- Use a fresh ID for every launch. The default is the torchrun rendezvous ID
  or the Slurm job and step IDs. An explicit `--run-id` is required for a
  static torchrun configuration that exposes the placeholder `none`. Each
  worker reserves its own rank and local slot before launch.

The external worker uses native runtime planning with prepared inputs.
The scheduled CayleyPy API also handles model preparation on each rank. The included CPU
process tests exercise 16 workers, shared rendezvous, and failure cleanup.
Physical throughput and solve quality on 16 or 128 GPUs require a hardware run.

Scheduler environment definitions are in the [PyTorch torchrun documentation](https://docs.pytorch.org/docs/stable/elastic/run.html)
and the [Slurm srun manual](https://slurm.schedmd.com/srun.html).
