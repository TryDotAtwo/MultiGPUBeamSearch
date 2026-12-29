# MultiGPUBeamSearch Python library

## Public package name

Install the multigpubeamsearch wheel and use `import multigpubeamsearch`.
For synthesis of directed CNOT circuits from binary matrices, see the
[packed CNOT API and cluster examples](CNOT.md).
The historical `cayleypy_native` imports forward to the same objects for compatibility.
This is the public Python namespace of MultiGPUBeamSearch; no import alias is needed.

## Automatic API (current main, 2026-10-25)

Install from the complete matching repository with
`pip install ./integrations/cayleypy_native`, or install its built wheel. The wheel
ships the Rust Python extension, Rust worker executable and matching native source.
Building from a checkout or source distribution requires a Rust toolchain;
CMake/Ninja, CayleyPy and PyTorch are package
dependencies. First search obtains checksum-pinned CUTLASS and builds/caches a
runner for the graph shape and visible CUDA architectures. Linux, an NVIDIA
driver, CUDA toolkit/nvcc and a C++ compiler are platform prerequisites; failures
are explicit. No driver installation or model training happens during search.

Build distributions with `python -m build ./integrations/cayleypy_native`. The
PEP 517 backend stages the matching native source for maturin without changing
the checkout. Editable installs place generated worker and extension artifacts
in the source package. The extension and worker are available to Rust runtime adapters; the
public search still uses the existing Python orchestration until the migration
is validated and switched separately.

```python
from cayleypy import CayleyGraph, PermutationGroups
from multigpubeamsearch import enable_native, NativeOptions

graph = CayleyGraph(PermutationGroups.lrx(8), device="cuda")
enable_native(NativeOptions(num_gpus=2))
result = graph.beam_search(
    start_state=[1, 0, 2, 3, 4, 5, 6, 7],
    beam_width=100_000,
    return_path=True,
)
print(result.path_found, result.path_length, result.get_path_as_string() if result.path_found else None)
```

No predictor means exact Hamming distance to the graph's central state, encoded
as a fixed untrained native MLP. An unchanged `Predictor(graph, "hamming")` also
works; a supplied learned predictor is never silently replaced by Hamming.
Supported learned model exporters remain explicit; arbitrary Python callables
are not automatically converted to native code.

Search defaults to strict `backend="native"` after `enable_native`.
`backend="torch"` calls ordinary CayleyPy; `backend="auto"` explicitly permits
pre-launch capability fallback. `beam_mode` keeps CayleyPy's algorithm meaning;
our adapter supports simple search. Importing the adapter alone changes nothing.

The automatic executor uses one implementation across the cohort.
The installed Rust plan considers the selected ranks, model, head and any
supplied runner before building. A standalone MLP with one output per
move and a Q dimension incompatible with the eight-element GEMM alignment
uses LibTorch. The scalar kernel has separate alignment requirements.
A prebuilt runner must pass the same artifact and device checks. For
the other supported shapes a new build keeps the deployed score reference
(LibTorch below SM80, CUTLASS from SM80). GPU names are diagnostic.
Matching model weights alone cannot establish identical keys across
executors.
`inference_backend` is an optional diagnostic override, separate from search
`backend`. MLPs and ensembles calibrate the selected executor when `autotune=True`:
native MLPs measure CUDA Graph replay, LibTorch MLPs measure the eager path,
and ensembles measure their actual ordered readout. The initial row proposal
covers the largest observed resident thread count rounded up to complete
parent expansions. An incomplete device description uses the native row
default. Calibration can cross that proposal. With calibration disabled,
the ABI and largest local quota constrain the unmeasured proposal.
Native VRAM planning still admits the requested beam. Requested GPU count is never
silently reduced. The global top-k equals the requested width; native storage
has its own alignment. Inspect `result.native_metadata` for beam width, executor,
profile, build/model identities and replay validation.

`beam_width` is the one semantic global beam. A notebook requesting `3_100_000`
must pass exactly `beam_width=3_100_000`; `2**20` is a different workload.
Candidate dispatch batches and inference microbatches are separate autotuned
execution parameters recorded in the native profile. They never replace or
silently reduce the requested global beam.

## Ensembles and inference-first calibration

The ensemble/autotune implementation described here is present in repository
`main`; the compatibility snapshot used below is
`1d2a1841a533cabe17c37961c208a2dd14137c00`. Install the adapter from the same
complete checkout so the Python package and embedded native source match. This
source snapshot is not a claim that a corresponding PyPI release exists.

```python
from multigpubeamsearch import NativeEnsemble, NativeOptions, enable_native

enable_native(NativeOptions(num_gpus=2))
# model_a/model_b/model_c are supported models or graph-bound NativeModel artifacts.
predictor = NativeEnsemble((model_a, model_b, model_c), (.6, .3, .1))
result = graph.beam_search(start_state=start, predictor=predictor,
                           beam_width=1_000_000, return_path=True)
```

The ordered ensemble has no fixed two-model limit. Coefficients are explicit
and are not silently normalized. Supported FP16 heads accumulate in FP32;
clamping and score quantization happen after the last head. On SM80 and newer,
the final GEMM performs the weighted accumulation in its CUTLASS epilogue.
Backbones currently use LibTorch; importing this API does not compile arbitrary
Python neural architectures. Automatic Python-model export currently accepts
MLPs. Graph-bound artifacts also support the registered Cube444 Transformer and
MLP families; additional native families still require adapter registration.

With autotuning enabled for an MLP or ensemble, Stream1 first measures inference batches on
all selected GPUs. The bounded sweep includes power-of-two batches, the actual
user/beam cap and a local refinement around the coarse winner. Selection uses
the slowest rank on each repeat. A challenger needs a faster worst observed
time than the reference's best. The range describes this sample. It cannot
certify future performance. An overlap keeps the reference eligible.
The downstream stage retains that inference batch. A grouped ensemble slot
must end on a microbatch boundary or hold all parents on the largest rank. When useful work justifies
further measurements it can vary outer batching, rings, shards and sort buffers
under the same admission rules. Complete-depth verification is optional.
For an ordinary MLP, the native row budget remains fixed too; increasing it
would change the inference batch that was just calibrated.
Every candidate must pass native memory admission for the actual requested beam.
Default calibration budgets are 90 seconds for the initial inference sweep
and 600 seconds for the pipeline. Admission, optional capacity discovery,
maximum-width refinement, downstream trials and any required half-width
comparisons share the latter deadline. A second launch receives the time
left on the clock. With the explicit `working` objective, Python sets aside the isolated
inference estimate for the first required half-width comparison before
pricing optional work. This estimate excludes preparation and communication.
Budget for the entire procedure when configuring a large job. No profile measured at 65,536 or 10M states is transferred as
certification of a larger requested frontier. A large optional full-frontier
check may require increasing `calibration_pipeline_seconds`.
Inspect `result.native_metadata['profile']` for the selected parameters and the
measured frontier scope. Isolated component probes are a scheduling proxy,
not a measured complete step or a global optimum. Small finite graphs or an early solution can prevent the search from filling
the requested beam for optional complete-step measurement.

`plan_cluster([8] * 16, beam_width)` computes a 128-rank layout, the exact
global top-k, and the per-rank frontier capacity. Under torchrun or Slurm,
set `NativeOptions(cluster_shared_dir=...)` on every rank for one
[scheduled CayleyPy search](CLUSTER.md#scheduled-cayleypy). An existing
runner can also use the [external worker](CLUSTER.md#two-nodes-with-eight-gpus-each).
The hardware evidence linked below covers two and eight RTX 3060 GPUs.

Raw receipts and SHA256-verified archives are on
[`codex/fast-autotune-evidence-20261009`](https://github.com/TryDotAtwo/MultiGPUBeamSearch/tree/codex/fast-autotune-evidence-20261009/test_results/fast_autotune_20261009).

The remainder records the older explicit setup API and historical validation.
Its default-auto and pinned-native setup descriptions do not describe the new
automatic entry point above. New execution evidence is recorded separately under
`test_results/cayleypy_api_20261006`; the old T4 acceptance is not evidence for
these updated bytes.

An optional Python wrapper around this repository's native beam search. Enable
it once, then keep calling `graph.beam_search(...)`. CayleyPy supplies the graph
and public result API; the supported native path runs our existing CUDA/NCCL
algorithm as a local subprocess. The public CayleyPy backend hook is used when
available; released CayleyPy 0.1.0 also works through an explicit reversible
in-memory wrapper. Neither library is patched on disk.

As of 2026-10-25, CayleyPy `main` at
`3cd11ecefc98e54d6fc0ccdec967d0bcc8ca4a93` does not contain the backend
registry. CayleyPy PR #207, head
`d74c3e1b1e80d7c89910d8c81bf21fded924299b`, contains the proposed hook but is
still open. Therefore released CayleyPy and current upstream `main` use the
opt-in reversible wrapper after `enable_native(...)`; importing this package
alone never patches the class. The registry path is used only when those hook
capabilities are actually installed, for example from the pinned PR head.

This first integration has passed end-to-end validation on **two real Tesla T4**:
LRX8, explicit prepared-model reuse, and a real N88/G24 Tetraminx artifact. Native
paths were independently replayed, including multiple moves and exhausted
budgets. This is integration evidence, not a trained-model Torch speedup claim.

## Installation

Install into your own Python 3.10+ environment. This package is installable from
Git; no PyPI release is implied:

```bash
python -m pip install "git+https://github.com/TryDotAtwo/MultiGPUBeamSearch.git#subdirectory=integrations/cayleypy_native"
```

For a checkout, `python -m pip install ./integrations/cayleypy_native` also works.
A built wheel has no dependency on the checkout's location or existence.

Native execution requires **Linux, CUDA-capable PyTorch, NCCL headers/library,
a CUDA toolkit with nvcc, a compatible C++ compiler and CMake**. Install the
CUDA-enabled PyTorch build appropriate for your system using its official
installation instructions; a CPU-only wheel cannot run native search. PyTorch's
installed NVIDIA NCCL wheel or a system NCCL installation can supply NCCL.
FP16 needs SM75+ (e.g. T4); BF16 needs SM80+. Python build helpers can be installed
with `python -m pip install cmake ninja`. This does not install nvcc or a driver.
Windows, macOS and CPU-only calls in `auto` mode use ordinary CayleyPy and explain why.

Prepare public source dependencies explicitly once:

```python
from cayleypy_native import NativeOptions, setup_sources

options = setup_sources(options=NativeOptions(devices=(0, 1)))
```

`setup_sources()` downloads immutable native and CUTLASS archives to
`~/.cache/cayleypy-native/sources/`, checks their pinned SHA256, safely extracts
them, and verifies cached source bytes on reuse. It returns `NativeOptions`.
The [native archive](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/f4feaff3fd0ac79bdde9cf46a95a007601762f89)
matches the managed native build inputs. Ordinary search uses the colocated
checkout or the wheel's verified bundle and can obtain missing CUTLASS sources.
Explicit setup prepares dependencies without compiling or launching a search.

The managed build cache covers native sources, vendored headers, Rust ABI
sources, dependencies, target shape, architectures and the configure recipe.
The output path is excluded from that recipe. Changing a reporting script
under `tools/` leaves the native cache intact. An exported prepared runner
is an executable snapshot. Request the required backend during preparation
to obtain its matching calibration program.

Use `setup_sources(offline=True)` to require an existing cache, or provide your
own `source_dir` and `cutlass_dir` for a network-free installation. Explicit
directories are caller-managed, not claimed to match the pinned snapshot.
`cache_dir=...` selects another local volume. Corrupt/incomplete caches raise an
error; setup never silently overwrites them. CUTLASS retains its own license,
included in its downloaded source archive. This repository's MIT license covers
the adapter and the native source snapshot used by this integration, not weights
or third-party dependencies.

## Keep the existing call

```python
from cayleypy_native import enable_native, setup_sources

options = setup_sources()  # Explicit setup; omit when only exercising CPU fallback.
enable_native(options)

# graph, start_state and predictor are the objects from your existing program.
result = graph.beam_search(
    start_state=start_state,
    predictor=predictor,
    beam_width=2**20,
    max_steps=100,
    return_path=True,
)
print(result.path_found, result.path_length)
if result.path_found:
    print(result.get_path_as_string())
```

Automatic export accepts a loaded, unmodified `Pilgrim` BatchNorm model or
`ResMLPDistance` LayerNorm model matching the native export schema, either directly
or inside the standard CayleyPy `Predictor`. Models must be in evaluation mode.
The adapter checks the complete class-level forward graph against the supported
schema before exporting. Linear, normalization, activation, embedding and container
children must be the exact supported PyTorch module types, without forward hooks.
The model must retain standard `nn.Module` call and attribute dispatch, including
`_call_impl`, and standard state-dict serialization without hooks.
A supported `nn.Linear(..., bias=False)` is exported with an explicit zero-bias
blob, preserving its output in the fixed native artifact schema.
A customized model uses the original CayleyPy search in `auto` mode and is rejected
in `native` mode.
Use the standard `Predictor` wrapper when torch fallback is expected; a raw
module is forwarded unchanged on fallback and must satisfy upstream's interface.
An upstream CayleyPy MLP, an arbitrary callable, a custom Predictor, or the default
Hamming heuristic is **not** silently translated into another model; it uses the
original CayleyPy search in `auto` mode.

For existing native weight artifacts:

```python
from cayleypy import Predictor
from cayleypy_native import NativeModel

predictor = NativeModel.for_graph(
    graph,
    weights_dir="/work/weights/exported-model",
    fallback=Predictor(graph, "hamming"),  # Optional, explicitly chosen fallback.
)
result = graph.beam_search(
    start_state=start_state,
    predictor=predictor,
    backend="native",  # Require our search; do not fall back.
    beam_width=2**20,
    max_steps=100,
    return_path=True,
)
```

`for_graph` declares the artifact's graph association. Use it only for weights
trained for this exact ordered graph, center and label encoding. It cannot prove
training provenance. If the manifest already has a graph hash, it must match.
NativeModel without `fallback` cannot execute an unsupported case through torch.
The fallback may be the original predictor instead of Hamming; its selection is
explicit and can affect search quality.
Runtime manifest keys must be literal, unique and top-level so the adapter and
the native runner cannot interpret the same artifact differently.
Runtime string values read by the native text parser must also use literal,
unescaped JSON strings. The artifact SHA256 includes the exact manifest bytes,
so even JSON-equivalent serialization changes invalidate a prepared snapshot.
Every FP16/BF16 weight blob is decoded and checked for finite values before use;
this also catches overflow introduced by FP16 conversion or BatchNorm folding.
Auto-export also requires PyTorch's process-global forward/pre-forward hook
registries to remain empty while inference semantics are validated; global
hooks cannot be represented by the native artifact.
For a manually supplied `NativeModel`, the adapter copies only the validated
manifest and required blobs into the private directory for that search. The
copy must retain the validated content hash, and only that private snapshot is
passed to native workers. Later changes in the caller's weight directory cannot
change the model being executed.

For a Q model with one output per generator, also pass `use_child_scores=True`.
Scalar models score child states. Generator order is preserved in both cases.
Native deduplication, scoring, rounding and beam management stay native; identical
frontiers or solution lengths to upstream are not promised.

`max_steps` is a strict bound on the complete returned path, including a
touch-BFS suffix. When `touch_bfs_radius` is larger than the available budget,
the adapter reduces the effective radius to at most `max_steps - 1` and reserves
the remaining steps for the native forward search. It also rejects malformed
native output whose complete path exceeds the requested bound. The configured
and effective budgets are recorded in each run's metadata.

Touch-BFS host expansion is capped at 1,048,576 entries by default. Set a
different finite positive uint64 budget with
`NativeOptions(touch_bfs_max_entries=...)`. Before CUDA inspection, model export
or a build, both normal search and `prepare_native(...)` require the
duplicate-free geometric worst case for the effective radius to fit this budget.
This conservative check may reject a neighborhood that would fit only because
many generated states coincide. The native builder also caps each next-frontier
reservation to the remaining budget. The entry budget and accepted worst-case
size are recorded in run metadata.

## Backend selection

| Selector | Behavior |
| --- | --- |
| `native` (default after `enable_native`) | Reject unsupported graph/model/runtime/options with `NativeUnavailable`. |
| `auto` (explicit fallback) | Prepare a supported native run; otherwise warn with a concrete reason and call the saved original method with the original arguments. |
| `torch` | Call the original method without probing CUDA or native compatibility. |

Already-solved states and zero-step budgets return directly after graph/argument
validation. They do not probe CUDA, inspect a model artifact, compile, or launch a
worker, and they do not create or require a writable cache. Their metadata reports
`run_dir=None` because no runtime artifacts exist. These deterministic boundary
cases therefore also work on a CPU-only host.

In `auto` mode, CUDA/runtime viability is checked before creating a cache run
directory. An unavailable cache is itself a preflight fallback reason, and a
later unsupported model/build removes its fresh private run directory before the
original CayleyPy method is called. Strict `native` failures retain any created
artifacts for diagnosis.

Importing the package does not activate it. `enable_native(...)` registers `auto`
and `native` using CayleyPy's public backend hook, without replacing
`CayleyGraph.beam_search`. `disable_native()` restores the previous default and
unregisters these names. Existing name collisions are rejected. Changes made by
another integration are not silently overwritten. Configure before launching
application threads; the process default is resolved at call time.

Older CayleyPy releases without the hook use a reversible process-wide wrapper;
in that compatibility mode already captured methods retain their session.
The PyPI release and the newer source API both report `0.1.0`, so support is
detected from capabilities rather than the version string. The strict native
Q-model path accepts `use_child_scores=True` as an adapter-owned option even on
released CayleyPy 0.1.0. A Torch call, or an `auto` fallback that needs Torch
child scoring, requires an upstream CayleyPy API that implements that option.

With the public hook, `graph.beam_search(backend="torch", ...)` accepts only
upstream arguments and an upstream predictor. For `NativeModel.fallback`
translation or `native_options` with the Torch selector, use the standalone
adapter function below.

For a single call without changing the class:

```python
from cayleypy_native import beam_search
result = beam_search(graph, native_options=options, backend="native",
                     start_state=start_state, predictor=predictor,
                     beam_width=2**20, max_steps=100, return_path=True)
```

Set `warn_on_fallback=False` in `NativeOptions` only if you intentionally want
silent preflight fallback. Compilation failures, corrupt artifacts, native worker
crashes, OOM, timeouts, malformed output and replay failures raise errors; they
never restart the search with another algorithm. `path_found=False` means no
solution was found within this run's budget, not that the state is unreachable.

## Initial compatibility boundary

| Component | Supported now |
| --- | --- |
| Graph | Permutation generators, one start state, target equal to graph center. |
| State | 1–150 logical positions; integer labels 0–127 for lengths up to128, and0–255 above128; matching center/start multiset. Repeated colors are allowed by the graph boundary. |
| Moves | Ordered gather permutations, 1–255 generators; touch-BFS additionally requires at most 32. |
| State specialization | Build uses `STATE_LEN=n`, explicit move count, and storage `ceil((n+4)/16)*16`; small states do not retain a fixed 128-byte stride. |
| Model runtime | Native MLP artifact, scalar or one output per move, FP16/BF16, supported BatchNorm-folded/LayerNorm schema. FP16 requires SM75+, BF16 SM80+. Only the standalone CUTLASS Q GEMM requires the move count divisible by 8. LibTorch accepts the exact move count. |
| MLP dimensions | `num_classes >= max(state_len, max_label+1)`, 1–1024 residual blocks, hidden widths divisible by 8, hidden1 >= hidden2, and square hidden2 residual blocks. This can rule out an otherwise supported colored graph. |
| Search options | Simple mode, global beam width, strict maximum path length, return path. Native touch-BFS uses `NativeOptions(touch_bfs_radius=..., touch_bfs_max_entries=...)`; its suffix stays inside `max_steps` and host expansion has a finite entry cap. |
| Device placement | The CayleyPy adapter manages local Linux CUDA devices or joins one [scheduled search](CLUSTER.md) across up to 128 GPU ranks with a shared rendezvous directory. |
| Not yet supported by this CayleyPy adapter | Matrix graphs, arbitrary models/tokenizers, PieceTransformer artifacts, custom destination, advanced/history taboo policy, reusing an upstream BfsResult, invoking local `graph.beam_search` inside a running torchrun worker. |

There is no puzzle-name whitelist. Representation/model/runtime capabilities
decide support. A compatible graph alone does not imply a compatible model.

## Builds, devices and evidence

Source and CUTLASS paths come from explicit `setup_sources()` or `NativeOptions`.
A build is cached by working-tree source
bytes (including dirty source), CUTLASS bytes, state/move shape, GPU architectures,
backend and compiler identities. Dimensions are passed explicitly to CMake, so an
old inferred shape cannot be reused accidentally. Native build internals are left
unchanged.

Alternatively, set `runner_path` to a trusted existing executable. Its sibling
`native-build.json` must match schema version 1, shape, backend, CUDA architectures
and the binary SHA256, and must retain the exact NCCL library path and SHA256 used
for the build. The wrapper-generated file is the reference format. Do not
manufacture metadata for an unverified binary.

Device indices are relative to PyTorch's current visible devices. An inherited
`CUDA_VISIBLE_DEVICES` mapping is preserved when selecting a subset. Each child
gets a private working directory, inputs, history and rendezvous files. Per-rank
stdout/stderr are redirected separately and merged in a fixed order, avoiding
interleaved result/configuration records. Inherited
native beam/profile/rank/repair/publication settings are filtered. No notebook
kernel or parent environment is modified by the worker launch.

The caller's GPU tensors/model stay resident while the native subprocess runs.
They can reduce the VRAM available to the native beam compared with a standalone
runner. First-call compilation, model export and process startup also have costs;
end-to-end performance must include them. This version does not provide zero-copy
CUDA tensor sharing or a persistent native worker.

Each nontrivial run is stored below `<cache_dir>/runs/<id>/` with model export, build and
native logs as applicable. These files contain states, paths and possibly model
weights; they are local artifacts and are not automatically deleted or uploaded.
The cache can be large. Keep it on a suitable local volume.

Native success returns `NativeBeamSearchResult`, a subclass of CayleyPy's
`BeamSearchResult`, with `backend == "native"` and `native_metadata`. Every path is
replayed with the original ordered generators even when `return_path=False`.
Metadata includes graph/model hashes, requested beam, observed effective beam,
devices, timings and log paths. An unavailable effective width stays `None`;
the adapter does not invent it. `debug_scores` is empty because native layer
scores are not currently exported through CayleyPy's diagnostic interface.

The current runner preserves an explicit positive global width even for a
partial batch. Storage alignment affects allocation only. For historical
comparisons check the effective width in the original logs. An older two-T4
LRX8 run requested 7 and expanded the logical width to 8192.

## Verification

From a source checkout, run the full CPU suite against current upstream `main`
(the reversible-wrapper path):

```bash
python -m pip install "git+https://github.com/cayleypy/cayleypy.git@3cd11ecefc98e54d6fc0ccdec967d0bcc8ca4a93"
python -m pip install -e './integrations/cayleypy_native[test]'
CUDA_VISIBLE_DEVICES=-1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest integrations/cayleypy_native/tests -q
```

Test the proposed registry separately; this pin is PR #207, not merged
upstream API:

```bash
python -m pip install "git+https://github.com/cayleypy/cayleypy.git@d74c3e1b1e80d7c89910d8c81bf21fded924299b"
CUDA_VISIBLE_DEVICES=-1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -B -m pytest \
  integrations/cayleypy_native/tests/test_dispatch.py \
  integrations/cayleypy_native/tests/test_registry.py -q
```

`examples/solve_lrx.py` is an offline smoke example. Without compatible weights it
exercises the explicitly reported torch fallback; providing native weights and a
Linux build runtime enables a strict native attempt. The tests use labelled fake
workers for process protocol checks, not as substitutes for a CUDA performance or
solve-quality result. See [VALIDATION.md](VALIDATION.md) for the measured scope.

Run the reproducible two-GPU smoke from the repository root after installing the
package (do not use an editable install for an installation acceptance run):

```bash
python integrations/cayleypy_native/validation/public_gpu_smoke.py \
  --output-dir ./test_results/cayleypy-native-gpu \
  --cache-dir ./test_results/cayleypy-native-cache --require-public-hook
```

This downloads pinned public sources and generates its own synthetic models;
no competition, pretrained weights, Kaggle account or private dataset is needed.
Omit `--require-public-hook` when checking the legacy CayleyPy adapter path.
Logs and generated weights stay local. The smoke checks both GPUs, path replay,
prepared calls, exhausted budgets, source-cache reuse and two state sizes.

The compatibility matrix must separately check released CayleyPy 0.1.0,
current upstream `main`, and the pinned PR #207 hook. The public-hook integration
and the public GPU acceptance harness, including cache-free host shortcuts, are
covered by tests only when that API is installed. Cross-call graph/model identity
is compared only for cases that launch native workers; deterministic host
shortcuts are checked separately.
Native CUDA tests require a real compatible machine; CPU protocol fixtures are
not a GPU performance result.

## Prepare explicitly for repeated searches

### Inference-first automatic sizing

Native automatic calibration first selects a numerically verified inference
microbatch using repeated slowest-rank measurements. Cache identity includes the
exact requested beam. The planner checks that beam on every selected GPU.
A first call can run directly after admission. When the history supports
further measurements, the tuner can measure Stream 3, concurrent Stream 4
jobs, final union and NCCL transport at those buffer capacities and build
proposals from the observed rates. Outer batching, staging slots, shard counts, flush
sizes and concurrent sort lanes can vary with a fixed inference microbatch.
The Python scheduler prices each additional measurement before it launches.
Component-only mode compares the measured service proxy. Full mode can
switch only after measuring complete layers.
Every proposal must admit the same effective frontier on all ranks. Native
component probes share persistent per-GPU processes and use an allocation
acknowledgement barrier before entering transport collectives.
The five-stream architecture and global selection semantics remain unchanged.

Automatic dispatch caps the reusable physical pool at the number of real
transactions on the busiest rank. Padded storage adds no dispatch work.
The default pool limit is 16. `BEAM_RING_COUNT_LIMIT` sets another positive
uint32 limit. The dispatcher recycles rings until all parents are processed.
The Python estimate is a pruning hint. The native planner owns admission on
every rank. Actual overlap depends on arrival and service times.
Manual configurations with an explicit `BEAM_RING_COUNT` retain that requested
count and must pass their own native memory admission.

The default reports best found Stream1 throughput and calibration duration.
By default `calibration_max_batch=None`. The first common observation covers
the largest rank's resident thread count in model rows. A scalar head needs a
row per move. An all-move head needs one row per parent. This proposal is a
starting scale, not a proof of occupancy or peak throughput. A positive integer
sets an explicit parent limit. The action, bank indices, state stride, native
epilogue and available work still constrain the batch. The runtime verifies
each selected allocation on every rank.
For an ensemble the adapter reads each verified member shape. One scalar
head is enough to require the expanded rows. A forward budget of D steps
uses the parent bound at D−1 for this observation. The final publication
can still contain K states at D.

In ordinary Python search the first scale can grow on a later call. A
completed search must supply both exposed work and observed cost. The
proposed comparison uses the same real parent count for both batches on
every selected rank. It checks integer keys on the sampled states for the
root, full batches, the timed remainder and both possible final rank remainders. Failure to
match, uncertain timing or insufficient space for the original width and
concurrency retains the previous sweep. This finite check cannot establish
numerical equivalence on all reachable inputs. An explicit batch limit
disables this extension. A later call can reuse matching comparisons without
starting a worker. Admission still checks the current memory on each rank and
can fall back to any previous verified batch in the chain. Resident searches
record completed full layers separately for each root, including warm calls.

The cache includes the observation domain and the exact requested frontier. During sizing,
the same call may bind a complete live sweep to the resolved width when the
inputs, active devices, probe shape, parent count and candidate sequence agree.
A capacity rejection, shared proposal or earlier cache hit prevents that shortcut.
A persistent MLP process keeps the model and CUDA context. Each new batch
recreates its scratch and any graph capture. The one-shot CLI remains available.

An oversized initial workspace gets a retry at the actual requested size.
If it fails for capacity before any usable result, the tuner prioritizes
smaller shapes and retains the untested larger ones. The planner can admit
a different verified batch from the same sweep. Any observed increase in
free memory on a participating GPU, or an unverifiable snapshot, invalidates a
pressure-limited cache. All cache hits require fresh memory admission.
Component profiles are cached for the same trained model, GPU cohort, precision,
frontier and inference reserve. Every reuse requires fresh all-rank native memory
admission with unchanged buffer geometry. Cached component timings remain a
scheduling proxy; they do not certify a measured complete search step.
Isolated component timings are a scheduling proxy; they are not a measured
complete depth or a proof of globally optimal performance. To measure the exact
full-frontier gap, use `NativeOptions(calibration_full_frontier=True)`; this
grows the ordinary native search to the requested beam, then measures five
complete saturated steps after one warmup step. Incomplete growth, an early
solution or an exhausted time budget cannot certify a complete frontier.
Isolated Stream1 calibration is a separate workload, not a same-state comparison.
Full-frontier calibration is optional for both numeric and automatic
widths. When requested, growth and full steps count towards calibration time. The default component calibration does not generate those
large frontier files. Small beams need not benefit from more GPUs: dispatch,
collectives and final selection can dominate a very fast inference pass.
The globally selected next frontier must be known before its states can be
materialized. This end-of-depth tail cannot all overlap inference of the same
depth. A communication stage slower than Stream1 also cannot be hidden merely
by allocating more rings. Diagnose the actual topology and full-depth trace
before attributing a large matched gap to the inference batch.
An optional comparison at any width must be justified by estimated useful
work, the measurement cost and the time remaining. A reference timing
alone cannot establish that a challenger is better.

`beam_width="max"` asks the scheduler to supply K. With the default
`maximum_objective="width"`, **only K** flows into the ordinary
integer-width admission, tuning and search. Owner layout, single-frontier
storage, the inference reserve, cache rules, the prior-work key and the
choice to measure extra full layers follow the same rules at that K.

Sizing uses the verified inference batch. For permutation actions on one
start it bounds a single layer using label counts in position blocks and
the relative group. With a known horizon it also counts words after idle
moves and inverse pairs cancel. Commuting actions admit a multiset bound.
The search still expands every original move. A smaller graph ceiling can
be admitted in one proposal. The storage bound charges a current state
and two live metadata banks per parent. Each proposal needs native admission
with CUB scratch, NCCL, the model reserve and GPU headroom. Ranks use the
same minimum memory snapshot as the workers.

The ordinary scheduler tracks the sort lanes and physical rings it would
prefer before applying the memory budget. Width proposals that lose either
are discarded. Stream 3 targets at least one resident wave of the compiled
marking kernel when enough work is available. The cohort uses the largest
resident work requirement among its ranks. The group size can change above
this target. Inference concurrency is preserved independently.
There is no requirement that a larger top-K cost the same per parent.

The resolver closes an integer bracket. It never rounds K to a multiple of
the shard alignment. Automatic schedules can switch with K, so a closed
bracket (`search_complete`) only describes the proposals tested.
`global_optimum_proven` is true only on reaching the independent upper
bound. A changed inference batch or reserve triggers fresh sizing. A
repeated unresolved state or exhausted deadline fails explicitly.

The normal search reports `maximum_beam.observed_full_layers` and
`first_observed_layer` when a completed depth expanded K parents across all
ranks. An early solution is valid without a full layer. The source of
`full_step_verified` distinguishes a live observation from an explicit
full calibration. Component estimates alone cannot set this flag. No
smaller reference trial or throughput ratio is required.

For historical comparisons, `maximum_objective="working"` distinguishes the admitted
memory ceiling, the full-step boundary and the chosen working width.
[FrontierCalibration](../../ARCHITECTURE_NEED.md)
requires a fresh half-width run with the same profile and at least one full
model microbatch per rank. Starting at the full-step boundary, retain the
larger width if its parents per second are at least four fifths of the
smaller run. Otherwise compare again starting at the smaller width. The
contract allows at most three comparisons and reports failure if none passes.

Read the individual times, time ratio, throughput ratio and timing sensitivity
in `maximum_beam.working_capacity.comparisons` on the Python adapter. The
[decision note](../../docs/validation/beam-pipeline-audit.md#what-the-working-width-rule-measures)
explains what the ratio can tell you. It provides no estimate of solve rate.
A layout for 128 GPUs has no corresponding physical acceptance here.

```python
import cayleypy
from multigpubeamsearch import beam_search, NativeOptions

result = beam_search(graph, start_state=start, beam_width="max",
                     native_options=NativeOptions(num_gpus=2),
                     backend="native", max_steps=100, return_path=True)
```

```python
from cayleypy_native import prepare_native, enable_native

prepared = prepare_native(graph, predictor, native_options=options)
enable_native(prepared.options)
for start in start_states:
    result = graph.beam_search(
        predictor=prepared.model,
        start_state=start,
        beam_width=2**20,
        max_steps=100,
        return_path=True,
        backend="native",
    )
```

Preparation is optional and strict: it exports the loaded model once, builds or
verifies the runner immediately, and stores owned copies under
`<cache_dir>/prepared/<id>/`. It does not search or patch CayleyPy. The returned
`PreparedNative` exposes `.model`, `.options`, `.preparation_dir`,
`.runner_sha256`, and `.preparation_seconds`. Passing
`native_options=prepared.options` on each search also works without changing
the globally configured options.

Later mutation or retraining of the original model does not update this
snapshot; prepare explicitly again to use new weights. Prepared model bytes,
including the exact `manifest.json` serialization, are pinned by SHA256, and
changing a snapshot artifact raises `NativeBackendError`.
Each search still checks graph/device compatibility, copies the exact prepared
artifact, verified runner and build-pinned NCCL shared library into its private
run directory, and validates every copy against its pinned hash. The private
NCCL bytes are stored as `runtime-libs/libnccl.so.2`, first on the worker's
`LD_LIBRARY_PATH`, so a concurrent package upgrade cannot change the loaded
dependency. The adapter then rehashes every private manifest/blob byte after
runtime preparation and immediately before launching fresh native workers.
Workers execute only the private runner copy. Successful paths are independently
replayed.
It skips exporter subprocesses, compiler/source discovery and source/CUTLASS
tree scans. This is not a persistent worker or a GPU-resident model cache.

No torch fallback is retained implicitly. To choose one explicitly, pass
`fallback=predictor` to `prepare_native`; that fallback is the caller's live
object, while native weights remain the frozen snapshot. Preparation itself
never falls back. A `NativeModel` constructed manually remains an unpinned
source declaration unless its optional `expected_artifact_hash` is supplied;
the per-search execution copy is always content-checked and isolated.


## Cube555 explicit blend (local integration candidate)

`tools.cube555.export.export_native_models(transformer_checkpoint, mlp_checkpoint,
layout_path, puzzle_info_path, output_dir, contract=contract)` returns two separate
`NativeModel` artifacts. Pass them in `NativeEnsemble((transformer, mlp), (.8,.2))`
to the public CayleyPy call. Cube555 uses150 distinct sticker IDs and30 ordered
moves; arbitrary150-position graphs are not admitted as these pretrained models.

The feature bodies run FP16 TorchScript with scoped graph optimization disabled:
profiling optimization otherwise changed real Transformer features after the first
call. Linear heads use the existing FP32 ensemble accumulation/CUTLASS epilogue.
This does not claim a fully fused native Transformer body.

Bounded RTX A4000 acceptance: real3/4-move cases solved and replayed identically
to the original FP16 model baseline at beam4096; inference and pipeline profile
cache hits verified. Notebook index1000 completed two steps without a solution.
Million-state beams,2xT4, multi-GPU Cube555 and saturated full-step throughput
were not tested in this acceptance. See `test_results/integration_20261025/REPORT.md`.
The prepared-source notebook remains unpublished.

### Hardware-specific full-step calibration

`NativeOptions(calibration_discover_capacity=True, calibration_full_frontier=True)`
uses native admission to report the largest admitted frontier in its bounded
profile search, reserving memory for measured inference. This diagnostic never
replaces the requested `beam_width`. `search_complete=False` denotes a lower
bound; memory admission is not a timing or full-step verification at that maximum.

Profile selection uses complete steps on the requested logical width. Physical
alignment cannot increase global top-k. Cached full-grid measurements require
matching hardware/model/runtime/width and fresh all-rank memory admission.
Changing the width requires its own measured profile. No hidden reduction is
allowed when the requested width cannot be admitted.

### Adaptive downstream search in the Python adapter

The tuner derives candidates from the GPU cohort, native memory limits,
graph dimensions, requested beam, measured inference batch, stage work and
transport times. Each distinct execution environment enters pricing once.
Name order and a fixed downstream percentage have no role in eligibility.
The trace separates analytical job counts from actual component and
full-depth observations. A coarse improvement can open another neighborhood.
Refinement stops when the candidate set is exhausted, costs exceed expected
savings, time expires or there is no separated improvement. Unmeasured
settings carry no performance claim.

`pipeline_calibration.adaptive_search` reports the domain, pruning, reason
for stopping and acquisition decisions. Inspect the selector's
`reference_source` to distinguish a previous control from a live trial.
A reused control requires fresh admission at identical physical geometry.
A partial grid cannot populate the completed-profile cache. Component-only
timings do not certify full layers.

#### Bayesian scheduling of optional full steps

On an exact-capacity runner the public native search supplies the forward depth
budget after reserving the requested goal neighborhood. To request full timing
for an existing graph, start state and supported predictor, use

```python
from multigpubeamsearch import NativeOptions, beam_search

result = beam_search(graph, backend="native", start_state=start, predictor=predictor,
                     beam_width=width, max_steps=depth, return_path=True,
                     native_options=NativeOptions(calibration_full_frontier=True))
search = result.native_metadata["profile"]["pipeline_calibration"]["adaptive_search"]
print(search.get("selector"), search["stop_reason"])
```

A new full comparison requires a live reference. After a matching completed
search, a stored reference can be used to **decide whether to compare**.
The first potential switch pays for a live refresh plus the challenger.
The selector reprices the challenger after the refresh. A cached control by
itself cannot select another profile. Earlier terminal calls at the same
input and execution conditions supply the expected full-layer count. The
maximum possible depth is only an upper bound. Without an exposure history
the scheduler keeps the required reference. It can also work with older
full-step-only runners, using whole-layer costs and a schedule model.

See the [selection audit and measurements](../../docs/validation/selection-domain-audit.md).

Publication validation: [Cube555 adaptive acceptance](../../docs/validation/cube555-adaptive-20261025.md). GPU scope and limits are recorded there.


### Reuse GPU resources across searches

```python
from multigpubeamsearch import NativeSession, enable_native

enable_native(options)
with NativeSession():
    first = graph.beam_search(start_state=start_a, predictor=model,
                              beam_width=beam, max_steps=depth,
                              use_child_scores=True, return_path=True)
    second = graph.beam_search(start_state=start_b, predictor=model,
                               beam_width=beam, max_steps=depth,
                               use_child_scores=True, return_path=True)
# All session-owned native workers and GPU allocations are released here.
```

The session retains model weights, static GPU buffers, streams and CUDA Graphs
between compatible calls. Each search gets fresh frontier/threshold/stop state,
history and separate result logs. A reused live session skips inference and
pipeline tuning; a cold session still uses matching validated disk profiles.
The context does not activate the CayleyPy backend: call `enable_native` first,
or use the standalone `multigpubeamsearch.beam_search` function inside it.

Graph/model artifacts, native binary, selected devices, beam, depth or options
changes close the old worker group before preparing another search. A new root
keeps the group when it preserves the usable automatic width and parent
domain. A different root cannot inherit a numerical batch switch justified
by sampled keys on its predecessor. The session checks this scope before
submitting work to either owner. A session owns one sequential group.
Concurrent searches and nested sessions are rejected. `session.close()` explicitly
releases resources; context exit also closes on exceptions. A timeout, failed rank
or invalid result destroys the entire group. Metadata `persistent_session` records
worker PIDs, request count and whether resources were reused. This is a local
multi-GPU session; it does not introduce a multi-node service.

`prepare_native` freezes exported artifacts; it is separate from `NativeSession`,
which owns live GPU resources. Process termination loses GPU resources, while
compatible profile files remain reusable through the same `cache_dir`.

For separate notebook cells, use an explicit session object:

```python
session = NativeSession()
result = session.beam_search(graph, native_options=options,
                            start_state=start_a, predictor=model,
                            beam_width=beam, max_steps=depth,
                            use_child_scores=True, return_path=True)
# Call session.beam_search again with another start when needed.
session.close()  # Release GPUs when finished.
```

The explicit call does not require `enable_native()`. Do not recreate `session`
in the search cell if the intent is to reuse it across cell executions.

`NativeSession()` selects the Rust owner when the installed package contains
the matching PyO3 extension and `beam-runner` worker. A direct native search
also creates a temporary Rust session when no explicit session is active.
Older installations retain the Python-owned compatibility path; pass
`engine="python"` to keep that path explicitly or `engine="rust"` to require
the Rust owner:

```python
session = NativeSession(engine="rust")
```

The same `session.beam_search(...)` and `close()` calls apply in either mode.
The first nontrivial Rust-owned search uses the managed source build and its
dependencies; it builds and verifies the C ABI library on demand. An externally
supplied `runner_path` is not supported by the Rust owner. Model preparation
and calibration still use the existing Python path. This is a runtime ownership
transition, not a performance claim.

An independent experimental option can reduce repeated host-side NCCL identity
checks for managed builds and prepared runners with NCCL provenance:

```python
session = NativeSession(engine="rust", experimental_parallel_nccl_identity=True)
```

The option also works with the Python session owner. It is off by default. The
session retains the ordinary whole-library SHA-256 and individual block digests;
every reuse rereads and hashes all library bytes in parallel. Reusing the full
digest depends on the collision resistance of each block's SHA-256. NCCL headers
are checked separately, and a file change detected during reading fails the
check. The cold call does extra hashing, and competing CPU work may make this
mode slower. For a prepared runner, the recorded header and library must remain
available and match its build receipt. On one two-RTX-3060 synthetic fixture,
five paired full repeated calls showed lower wall time; this does not establish
an isolated GPU-step speedup or performance on other profiles.

An additional default-OFF experiment retains one private MLP model snapshot
within a session:

```python
session = NativeSession(engine="rust", experimental_reuse_model_snapshot=True)
```

It applies to an explicit `NativeModel` using the MLP backend in strict
`backend="native"` mode. Live PyTorch models, ensembles and fallback mode keep
their existing preparation. Source and retained files are validated again before
reuse; changed model content or cache directory creates a new snapshot, and a
damaged retained snapshot fails the call. Only a compatible, already-loaded
worker avoids a new copy; a worker restart copies to its own run directory.
Snapshots remain in their run directories after the session closes. For the
MLP/CUTLASS path, each newly started rank additionally hashes its own loaded
host buffers and the exact manifest bytes used for parsing, and the controller
requires a matching receipt from every rank. `mlp_host_binding` in the result
metadata describes that initial verification; it is not a GPU-memory rehash.
An external runner without these receipts fails in this experimental mode.
This check happens before the result is returned; an older external runner may
execute the first search and write its private history before it is rejected.
The binding has CPU tests and bounded one/two-RTX-3060 session checks; other
hardware and models remain unverified. The ordinary loader and LibTorch/ensemble paths do not
have this binding and can still encounter a concurrent file change between
verification and native reading. `result.native_metadata["model_snapshot"]`
records reuse, the snapshot directory and artifact bytes copied for that call.
With `engine="rust"` and the matching extension, Rust owns snapshot storage,
content identity, bounded copy and cleanup; the metadata includes
`model_snapshot.owner == "rust"`. Python still validates model format and the
retained snapshot before submission. Older extensions without the store keep
the Python implementation. Linux publishing uses atomic `RENAME_NOREPLACE`;
unsupported filesystems return an error, and network filesystems used by Slurm
have not been verified. Cancellation is cooperative and can arrive after the
final check while the snapshot is being published. The option remains off by
default; its measured scope and results are recorded in
`test_results/refactor_20261114/STAGE_RUST_MLP_SNAPSHOT.md`.

Multi-GPU searches can opt into tiled Stream 3 owner partitioning and a single
shared Stream 5 exchange slot independently. Each option accepts `True` or `False` to pin a
decision. The default `None` allows the measured path to choose. Both options
have no effect on one GPU.

A rejected inference batch can retry the smaller receive layout at the same
beam and batch before trying a different batch. With full-frontier tuning and
a known forward depth, the tuner reuses the winning geometry's measurements
and compares admitted routing variants when the remaining work can amortize
a full cohort. The slowest rank determines layer time. Component timing alone
does not measure owner routing. Short searches retain the admitted mode.
Only an explicitly requested historical paired comparison freezes the layout.

```python
options = NativeOptions(num_gpus=2, stream3_owner_tiled=True, stream5_shared_slot=True)
```

Use a runner built from the matching sources. Each option is applied before
capacity planning and calibration and is part of the downstream profile identity.
The runner reports the active modes as `STREAM3_OWNER_TILED` and
`STREAM5_SHARED_SLOT` in worker stdout. With a shared slot the default receiver
reuses the local pending buffer after local publication. The shard still needs
room for both local and incoming candidates.

The existing Stream 4 index-sort implementation can be explicitly selected for
a managed build:

```python
options = NativeOptions(num_gpus=2, experimental_index_sort=True)
```

The default remains off. The option independently selects Stream 4 index sort;
it does not enable the other experimental CUDA sort/scan/partition switches.
Managed runners and the Rust CUDA library must agree on this setting, and the
setting participates in the build cache identity. A prepared external runner
requires a build receipt that declares the matching option. Changing the option
in a resident session releases the old worker group. The Rust owner also requires
a matching rebuilt Rust extension; older versions do not recognize the enabled
option. This switch is experimental and does not imply a speedup or validation
on a user's workload.


### Shared profiles from GitHub

The matching source checkout or installed source bundle includes the [profile registry](../../profiles/README.md).
Lookup order is local cache, exact-compatible verified registry proposal, then normal automatic calibration.
A registry proposal still receives fresh all-GPU numerical/timing and memory checks; a transferred profile
is never a fabricated current-host full-step measurement. Profile identity includes the exact graph,
model/blend, frontier, native source and hardware cohort. Changing the beam or model triggers its own lookup.

The portable [Cube555 notebook](../../kaggle/cube555_github/cube555-native-2xt4-blend.ipynb)
uses `graph.beam_search` inside `NativeSession.activate()`. It uses all visible allocated GPUs by default
and a configurable user cache, without Kaggle-specific paths. Driver installation and cluster resource
allocation remain prerequisites; the notebook operates on one allocated GPU node.


### Search policy through the CayleyPy call

```python
result = graph.beam_search(
    start_state=start, predictor=predictor, backend="native",
    beam_width=1_048_576, max_steps=140, return_path=True,
    solution_mode="collect", collect_extra_depths=1,
    max_collected_solutions=2000, bfs_radius=0, bfs_max_entries=1_048_576,
    reflect_mode="off", reflection_source=None,
)
```

`solution_mode="first"` stops at the first hit; `collect` keeps the native collection window and capacity. `result.path` is the best collected path, and `result.solutions` contains all unique replay-checked paths. `collect_extra_depths` counts forward depths after the first hit. `bfs_radius` reserves a suffix within `max_steps`; the entry budget fails explicitly if insufficient. These native extensions require `backend="native"` and are never silently dropped on Torch fallback. `beam_mode="simple"` remains a distinct upstream search policy.

Reflection accepts `off`, `after_original`, or `only`. `only` requires a replay-valid original solution as `reflection_source` (move indices); `after_original` uses the original search's best solution. Inverse generators must exist. Reflected solutions are transformed back and independently replayed in the original frame. Collection capacity applies separately to each orientation.

The public Kaggle notebook is a focused Cube555 example. It loads the bundled graph and scramble states, builds the Transformer/MLP blend, and calls CayleyPy's `graph.beam_search`. Its first cell exposes the puzzle range, model files and blend weight, beam, collect, BFS, reflection, GPU, output and publication settings. Profile selection remains automatic.

For another problem, use `multigpubeamsearch` directly: build or load a CayleyPy graph, provide a supported predictor/model, then call `graph.beam_search` with `backend="native"`. The package's graph loading, replay, saving and publication helpers stay generic; this notebook does not add a generic graph/model configuration layer.

Native execution supports permutation graphs with state length up to 150 and model families with a registered exporter, including a compatible `NativeModel` artifact. New model architectures need an exporter. The results catalog requires compatible model metadata and two-GPU Kaggle provenance; other replay-checked results can be saved locally.

`multigpubeamsearch.publication.publish_result` uses the pinned cayleypy-beam-results client and submits only replay-checked solution envelopes. It preserves payloads and receipts on failure; users do not need a GitHub token.

### Owner transport format

Pin `NativeOptions(stream5_compact_wire=True)` for 24-byte remote candidates
or pass `False` for 32. The direct runner accepts `BEAM_STREAM5_COMPACT_WIRE=1`.
The default `None` can buy a full-layer comparison as part of requested
full-frontier calibration. A regular call can reuse a measured pair at the
same root, hardware, topology, inference and admitted geometry. It accounts
for the observed time outside the saturated cohort and the expected number
of full layers. Absent usable evidence, the ordinary encoding stays active.
See `profile.pipeline_calibration.wire_decision` for a replayed decision.

The receiver recovers
the sender from the current NCCL receive intervals. Hash128, score keys, moves,
parent links and order are unchanged. This is independent of the number of
send slots. The final materialization protocol is unaffected.
