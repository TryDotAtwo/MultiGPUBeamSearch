# Beam pipeline audit and Bayesian measurement policy

Scope is the permutation search on MultiGPUBeamSearch main at `dfa62e9d`, the
CayleyPy native entry point and its active CUDA code. The Rust migration branch,
the separate single-frontier branch and custom CNOT scoring have separate
execution paths. Conclusions here concern the indicated paths on main.

## From an instruction to the collective

| Level | Observation | Consequence |
| --- | --- | --- |
| Values in one lane | [GNN projection](../../cuda/stream1_gnn_projection.cu#L44-L74) rounds the residual sum with FP16 addition, accumulates in FP32, rounds the affine result before GELU and emits FP16. | Fusing or reassociating these operations can change a score at the selection boundary. Preserve these rounding points in the reference. |
| Warp and block | The GNN assigns a row to a warp, keeps several channel values live per lane and reduces statistics with shuffles. Four warps process separate rows. The folded MLP instead holds four independent FP32 sums per lane and reads a common state from shared memory. | Increasing channel chunks adds live values. Extending a reduction beyond a warp requires ordering the last read before shared storage is recycled. |
| Shared state | The [folded input](../../cuda/stream1.cu#L165-L240) launched 128 threads with one byte per thread. A 150-position model could read 22 positions that no thread staged. | Fixed with a block-stride loop over the logical length. A row uses one uniform validity predicate. All lanes reach the barrier before inactive outputs exit. The model loader checks the logical width. |
| Cross-warp reduction | Both [MLP LayerNorm kernels](../../cuda/stream1.cu#L351-L451) reused the sum buffer for variance. Warp zero could write index zero while another warp had yet to read the mean. | Fixed by a block barrier after the mean read in both kernels. These two changes concern generic native MLP execution. They establish no defect in a separate LibTorch ensemble. |
| Compaction | [Stream 3](../../cuda/stream3.cu#L78-L118) keeps equality at the threshold. A 256-thread count uses 9 block barriers and the [inclusive scan](../../cuda/stream3.cu#L205-L230) uses 17 more. [Tail fill, sort and reduction](../../cuda/stream3.cu#L1242-L1266) still process the nominal batch. | Thresholding reduces live records and possible sends. It does not reduce the fixed sort length here. A warp ballot plus a scan over eight warp counts is a candidate if profiling points to barriers. Keep the original candidate ID in the payload. |
| Blocks across the GPU | For U local unique records and W ranks, [count and scatter](../../cuda/stream3.cu#L423-L515) scan U owners for each rank twice. Remote readers finish before the single local block compacts in place. The adapter disables the experimental owner radix route. | Roughly 2WU logical owner comparisons per batch. This is separate from the number of NCCL records. Compare the existing radix route or tiled histograms at fixed U, scratch capacity and skew before selecting a replacement. |
| Ranks | [Stream 5](../../cuda/dispatcher.cu#L3476-L3523) learns actual counts, checks its own receive limit, then submits NCCL payload operations. With B records per sender the default [receive slot](../../cuda/static_memory.cu#L751-L759) holds 2B. Three peers can collectively address more than 2B to one receiver. | At W ≥ 4 the admission reservation alone gives no worst-case guarantee. A rank can throw while other ranks submit payloads. This is an outstanding skew risk. A remedy needs an agreed bounded schedule or collective rejection before payloads, preserving every record. No observed hang or incidence rate is claimed. |
| Whole step | [Scratch](../../cuda/static_memory.cu#L787-L806) uses a maximum across phases. The persistent current frontier remains separate. [Materialization](../../cuda/static_memory.cu#L1002-L1028) includes another full local state array plus transfer slots. | Chunked final exchange on this main revision still has two live state arrays. Do not add all phase sizes together or infer that the old frontier is available for arbitrary writes. |

### Compiler evidence

The [CUDA 12.8 build](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51935734547)
used SM86, CUTLASS, 150 logical bytes, 160 physical bytes and 30 moves. The
fixed folded kernel uses 28 registers per thread and 160 bytes of static shared
memory per block. Each fixed LayerNorm uses 21 registers per thread. All three
report zero stack and spill traffic in ptxas. These are compile-time resources.
The follow-up hardware check is a tail-sensitive scalar MLP against the
independent scorer, covering the residual and plain LayerNorm paths, followed
by comparison of scores, selected states and replay on the same input.

### Stream 2 parent representation

One lane owns one candidate in [the direct path](../../cuda/stream2.cu#L132-L162)
and [the CUDA Graph path](../../cuda/stream2.cu#L262-L292). The lane loads a
generator index, dynamically indexes the parent, loads a Zobrist entry and
folds its two words into the running hash. With 30 moves a warp often shares
parents while lanes access different move rows separated by 160 bytes.

The [SM86 compiler comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51936751222)
changed only the two parent copies to const references in a temporary source.

| Kernel and representation | Registers/thread | Stack bytes/thread | STL | LDL | LDG |
| --- | ---: | ---: | ---: | ---: | ---: |
| Direct, copy | 54 | 176 | 10 | 9 | 98 |
| Direct, reference | 46 | 0 | 0 | 0 | 97 |
| Graph, copy | 40 | 176 | 10 | 9 | 99 |
| Graph, reference | 44 | 0 | 0 | 0 | 98 |

These are static SASS instruction counts, independent of loop trip counts.
All four builds reported zero register spills. The local array traffic would
be missed by looking at spills alone. The reference instead makes some loads
depend on a global pointer. A cache hit and a coalesced transaction have
different costs from a scattered miss. The graph variant also needs four more
registers per thread. The working kernels retain copies pending same-input
GPU evidence on memory transactions, active warps and complete layer time.

## Plugin audit

BFS 0.1.11 was enabled and readable. Its identity rules distinguish a lookup
key from a proof of state equality. Beam Search 0.1.24 covers warp ownership,
thresholds, prefix collisions, replay and bounded storage. The following gaps
matter for this implementation.

* Both copies of `cayleypy-stream-contract.md` and the old project guardrail
  describe 120/128 bytes and offset 120. That is one build. [The ABI](../../src/config.hpp#L9-L24)
  parameterizes all three. Persistent padding is zero and a transient target
  index starts at `STATE_LEN`. [CandidateMeta](../../src/types.hpp#L22) remains 32-byte aligned.
* [Stream 4](../../cuda/stream4.cu#L607-L615) reduces by the full Hash128 key.
  Its existing sort/reduce contract and global selection survive these changes.
  For a domain of size 10^100 a 128-bit hash cannot be injective. Equal winners
  under current hashing and collision-free state equality are separate claims.
  Certifying the latter needs a forced full-key collision and a means to compare
  the underlying states at every lossy deduplication point, including Stream 3.
* `tune-gpu-beam-profiles` describes a nearest table anchor and fastest stable
  row. The implementation already goes further with all-rank admission, workload
  identity and measured service proposals. GPU Engineering 0.1.31 also calls for
  pricing specialization and validating compatibility. A tuning guide should
  connect a lane's dependency chain to registers, local traffic, bank conflicts,
  resident blocks, contention and finally the slowest-rank layer time. Device
  names alone cannot establish these properties. The [T4 name check](../../integrations/cayleypy_native/multigpubeamsearch/backend.py#L190-L197)
  remains a policy exception in this revision.

## What the Bayesian selector decides

The reference is MultiGPUBFS `27dc2fb7`, `multigpubfs/pilot_value.py` and the
optional-pilot caller in `execution_selection.py`. The reusable idea is to buy a
measurement only if its information can repay its cost. BFS exhaustion and a
bound on the entire domain are unsuitable for a beam with repeated states.

The [selector](../../integrations/cayleypy_native/multigpubeamsearch/bayesian_selector.py)
operates after native admission and component screening. It schedules optional
full-step comparisons at the coarse and refinement stages. Its model is a
one-probe approximation with explicit assumptions.

1. For one root, d moves, width K and remaining forward depth D, at most
   H = max(0, D − ceil(log_d K)) steps can start full for d > 1. The code uses
   integer growth, including K = 1 and single-move cases. Deduplication and early
   success may reduce H. This is an optimistic horizon for one request.
2. Version 2 uses one observation per valid comparison of cohorts at the same
   K and rank count. For a nonzero log component-work ratio x, classify the
   measured full-step difference against the baseline as reversed, unresolved
   or aligned. A directional result requires the same separated intervals and
   improvement margin as the runner selector. Tied component work gives no
   direction. A rejected or throttled cohort gives no update.
3. For the categorical probabilities p, the determinant of the multinomial
   Fisher information in two free coordinates is 1/(p₁ p₂ p₃). The Jeffreys
   reference density therefore gives a Dirichlet(½, ½, ½) posterior base. With
   nᵢ comparisons per class, the next direction has predictive weight
   (nᵢ + ½)/(Σnᵢ + 3/2). One reversal gives 0.6, 0.2, 0.2. A later change of
   ranking remains possible. Start a new model for each calibration.
4. Direction alone does not predict a speedup magnitude. The reference
   contribution for each class uses reciprocal, constant and proportional
   service-time scenarios. Each observed direction contributes its measured
   absolute log-time effect, oriented by the new component-work ordering.
   An unresolved effect contributes no gain. This is an explicit transfer
   assumption within the current workload. The prior expresses symmetry,
   without attributing fleet frequencies to unseen hardware. The model does
   not identify speedups at identical component estimates.
5. Pilot cost uses one warmup, the actual timed repeat count and the largest
   observed excess of elapsed wall time over these steps. Do not clip a
   fourfold service change to a twofold cost. Require the largest scenario
   to fit the remaining time. Record the break-even number of full steps and
   the net seconds at H. Select the largest positive opportunity and update
   after it runs. The deadline is enforced by the launcher.
6. Only accepted slowest-rank measurements can replace the current runner.
   Unfinished grids stay out of the completed-search cache. Cache identity
   includes the policy version. Counts, K, scores, placement and history
   remain fixed within a comparison. Early solutions reduce actual return.

### Earlier control-path evidence

The [hosted CPU run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51936553549)
for version 1 passed 27 tests including the PyO3 receipt validator. In the [public API fixture](../../integrations/cayleypy_native/tests/test_bayesian_selector.py),
K = 16, d = 3 and touch radius 2 gave H = 0 at depth 5 and H = 127 at depth
132. Only the second call measured the challenger. The selected environment
reached the runner boundary and CayleyPy replayed the returned path in both
cases. A separate two-rank fixture reverses the ranking after contrary evidence.
Timings and the worker were simulated. This establishes control flow, without
establishing real GPU savings or race freedom.
