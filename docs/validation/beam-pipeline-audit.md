# Beam pipeline audit and Bayesian measurement policy

Scope is the permutation search on MultiGPUBeamSearch main at `dfa62e9d`, the
CayleyPy native entry point and its active CUDA code. The Rust migration branch,
the separate single-frontier branch and custom CNOT scoring have separate
execution paths. The original audit below concerns those paths on main. The follow-up
[transport and storage measurements](stable-owner-exchange.md) cover the
integrated changes and their limits.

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

The versions in the findings below describe the initial review. The
follow-up uses Beam Search 0.1.26 and GPU Engineering 0.1.33. Their
measurement rules distinguish maximum possible work from expected
remaining work. The BFS maintainer reported the 0.1.12 update. The
decision model and evidence below apply these rules to the beam path.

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
  names alone cannot establish these properties. The original audit found
  a product-name exception. The current [automatic route](../../integrations/cayleypy_native/multigpubeamsearch/backend.py)
  selects the common SM80+ implementation only when all ranks support it.
  Explicit executor overrides retain their own capability checks.

## What the Bayesian selector decides

The reference is MultiGPUBFS `27dc2fb7`, `multigpubfs/pilot_value.py` and the
optional-pilot caller in `execution_selection.py`. The reusable idea is to buy a
measurement only if its information can repay its cost. BFS exhaustion and a
bound on the entire domain are unsuitable for a beam with repeated states.

The [selector](../../integrations/cayleypy_native/multigpubeamsearch/bayesian_selector.py)
works with the [component scheduler](../../integrations/cayleypy_native/multigpubeamsearch/component_purchase.py).
The Python adapter prices a new component observation before launching it
and then prices a full step conditional on the actual result. Both stages
share the exposed workload forecast.

1. For one root, d moves, width K and remaining forward depth D, at most
   H = max(0, D − ceil(log_d K)) steps can start full for d > 1. The code uses
   integer growth, including K = 1 and single-move cases. Deduplication and early
   success may reduce H. This is an optimistic horizon for one request.
2. The directional model uses one observation per valid comparison of cohorts at the same
   K and rank count. For a nonzero log component-work ratio x, classify the
   measured full-step difference against the baseline as reversed, unresolved
   or aligned. A directional result requires the same separated intervals
   as the runner selector. Tied component work gives no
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
   the net seconds at H as diagnostics. Only a positive forecast of net
   savings can buy the next pilot. The launcher enforces the deadline.
6. Only accepted slowest-rank measurements can replace the current runner.
   Unfinished grids stay out of the completed-search cache. Cache identity
   includes the policy version. Counts, K, scores, placement and history
   remain fixed within a comparison.

### Version 3 and the remaining workload

At entry, read the aggregate of earlier terminal calls for the same problem,
initial state, scorer, binary, devices, K, depth and stopping options.
After parsing the terminal result and validating the actual width, increment
the aggregate once. A depth earns credit only when every worker published its
completion and the summed input was K. A solution found before publication
can legitimately leave one final start without a completion. Missing ranks,
holes, failed launches and incomplete cohorts give no new observation.
The cache stores a key digest and three counters, with an empty-history
fallback when it is absent or busy.

Let n count eligible requests, r count those with at least one complete full
layer and S sum all such layers. A Bernoulli Jeffreys prior for reaching any
full step gives (r + ½)/(n + 1). Given that event, the Bayesian bootstrap
mean duration of the positive observations is S/r. Their product estimates
useful remaining steps. A history containing only zeroes earns zero credit.
With no observations the forecast is unknown and the reference is retained.
H can disqualify an impossible purchase. It cannot buy one.

Given the measured incumbent, predict a challenger band using the largest
observed upper-endpoint to median ratio on this request. Pool outcomes into
those with a separated interval and those that retain the incumbent. Only
the former can contribute, at the gap between the incumbent's lower endpoint
and the projected upper endpoint. Multiply the scenario-weighted gap by
the work forecast and subtract the entire expected wall cost. In particular,
a cheap component with a projected difference hidden by timing noise has
zero credited gain. The same rule prices owner alternatives in a separate
family. A pass over the measured affected service (Stream 3 or transfer)
sets a sensitivity scale for worsening, masking and reciprocal improvement.
No improvement of an unmeasured implementation is recorded as a result.

An actual switch still needs a complete admitted cohort and non-overlapping
timing intervals. The policy has no additional fixed 2% or 5% improvement
margin. An explicit comparison argument can add a caller's own margin. The
new PyO3 module advertises this rule. Python uses its compatible implementation
when paired with an older wheel.

This model assumes comparable future durations given a positive result and
comparable relative timing dispersion within the current run. It is a one-step
decision model. It does not establish an optimum across future roots, new
hardware or changes in numerical behavior. Optional measurement and the
mandatory reference are priced separately.

### Paying for component observations

The [public adapter](../../integrations/cayleypy_native/multigpubeamsearch/pipeline_autotune.py)
first obtains a reference on the requested beam. It keeps the inference
batch fixed. It derives distinct candidate settings from native bounds,
alignment, local work, the admitted layout, SM count, L2 size and measured
service demand. The named memory lower bound can rule out a configuration.
Only native all-rank admission can approve one. The pool is a finite
coarse-to-fine exploration, without a claim of exhaustive optimality.
Labels and the isolated downstream-to-inference time ratio do not prune
that pool. There is no preset number of trials.

Before each optional measurement, predict three possible component times
from the measured center. One scales each service by job counts, one keeps
the observed center unchanged, and one scales by item volume at the
proposed capacity. The service calculation keeps the same inference
contribution in every case. Update the categorical Jeffreys weights once
per valid observation by the nearest log time. A tie between the nearest
models supplies no update. These are transfer hypotheses for planning.

In full-step mode let V(s) be the net expected seconds saved by a full pilot
after seeing service time s. The credit for seeing s is zero if the pilot
cannot fit or cannot repay its own cost. Otherwise the credit is V(s).
Average these credits using the three predictive weights and subtract the
component transaction cost. Component-only mode uses the separated
downstream service reduction directly, in its own proxy units. It never
claims a faster full search.

The initial cost includes measured all-rank startup, admission, component
service and teardown. Subsequent decisions use the largest observed
transaction time in this calibration. This empirical allowance can
overestimate cheap geometries and underestimate the first costly one.
The launcher enforces the caller's remaining budget. A component
transaction can use at most its expected gross credit after contingent
trials. A full trial gets the greater of the largest priced scenario and
the gross benefit before measurement costs, subject to the same user
deadline. This permits all modeled outcomes and limits any further
overrun to the estimated break-even value. Admission and execution share a
clock for each owner comparison. A timeout discards the partial observation,
stops the workers and restores the outer deadline.

The component measurement with the largest positive net value is taken.
Before a full benchmark the planner releases its allocations. The actual
component result can cancel the proposed full benchmark. Only a measured
winner can reach the search. A partially compared set stays out of the
completed-profile cache.

This change covers the Python adapter with the exact-capacity protocol.
The separate Rust command-line candidate generator has its own policy.
The Rust timing and cache checks cited below concern interval separation.

### Reusing an admitted reference

A completed search with no economic case for a challenger can still supply
a useful control. Saving that cohort as a *finished tuning result* would
prevent the next caller from pricing a challenger when there is finally a
history of completed work. Discarding the control forces a second payment
for the same full-depth measurements.

The [reference cache](../../integrations/cayleypy_native/multigpubeamsearch/reference_cache.py)
keeps only the full control times and transaction duration. A natural-growth
request first admits every rank again. Its key includes the root, scoring
and build identity, ordered GPU identities and topology, benchmark protocol,
exact K and physical plan. Unused budget headroom can vary when every
allocation remains unchanged. Fresh component timings and a terminal
workload observation are required to reprice the reference.

At the first prospective full comparison, let C be the observed reference
transaction time and U its timing envelope. The selector charges C in
addition to the candidate transaction and reserves U against the deadline.
The same rule is applied inside each outcome of a proposed component
measurement. If a comparison pays, the selector measures a fresh control
and reprices using the new observation. It can then cancel the candidate.
A routing comparison uses the same rule. A prior-only decision cannot enter
the complete grid cache. This is separate from a fully validated profile
cache hit.

The history reader uses the batch **after** native admission. The writer
uses the actual width and outer batch at dispatch. A working-width fallback
for a maximum request therefore supplies no observations for a larger K.
A rank log with a missing contiguous suffix is checked against the native
completed depth count. Earlier observations with ambiguous attribution
are retained under their prior key.

[Control and routing checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51987304349)
exercise reuse, refresh and an aborted prospective switch.
[Exposure tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51988167610)
exercise a memory-limited batch, a reduced working width and truncated
history. These are hosted CPU tests with simulated native times.

### Full-step-only runners

For older runners that lack per-component measurements, the
[full-step policy](../../integrations/cayleypy_native/multigpubeamsearch/full_step_only.py)
uses the same hardware-derived schedule proposals and all-rank admission.
It freezes the model microbatch. Older scalar scorers keep their outer
row budget. The planner releases its allocations before the full control.

Let T be the slowest-rank median control time and I the measured isolated
inference time at the same global parent count. When 0 < I < T, a model
with job-count or volume ratio r predicts I + (T − I)r. Include its
reciprocal-response model I + (T − I)/r and a masked model T. Counts cover
producer transactions, Stream 3 groups, sort waves, sort volume, shards
and union volume. These are hypotheses about the exposed time. T − I is
neither an isolated kernel measurement nor a lower bound on potential gain.
Without an identifiable exposed difference the implementation keeps
the control and records the reason.

Collapse duplicate prediction vectors across the proposed domain. Use a
categorical Jeffreys prior with half a count per distinct response. Update
once when both ends of a measured log-time ratio interval select the same
unique nearest model. An ambiguous interval receives no vote. The common
pricing rule includes admission, launch, warmup, all measured repeats,
the remaining deadline and the estimated number of useful full layers.
Only complete, admitted timing cohorts can replace the control.

[Hosted CPU coverage](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51989750280)
includes session and one-shot launches. In a four-profile fixture, the
fourth proposal uses an outer batch of 131,072 parents with 8,192 per
model forward. It wins only under the supplied timings and sufficiently
long prior work. Those sizes set no policy constants. The explicit
[diagnostic sweep](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51990098422)
uses the supplied candidate set and deadline. It has no fixed proposal or
round quota. It is separate from the automatic purchase decision.

### When to refine the inference batch

A [GPU call](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51991736482)
reached the former 70% phase split with no accepted center. Python tried
to select one and stopped immediately. The diagnostic identified a
telemetry rejection. It did not establish that a thermal event occurred.

Use the same bounded coarse and local proposals in both controllers.
With no valid center, keep looking for one until admission or the caller
deadline stops the search. Failed measurements remain ineligible.
With one, reserve the declared local neighborhood only when starting
another coarse probe would jeopardize its coverage. For n eligible
neighbors, the earliest estimated cost of the extra probe followed by
the local sweep is n·t + max(t, A). Here t is the fastest complete
telemetry-verified follow-on wall observation on this host, including
measurement overhead. The first call includes cold setup and gives
no such observation. A is the existing per-start
[allowance](../../ARCHITECTURE_NEED.md#L3269-L3274). Each new launch
checks admission again. Unstarted coarse probes stay in the queue.

This is resource planning inside the requested inference sweep. It
gives breadth priority while the declared local sweep appears to fit.
An unseen batch may take a different time or be faster than any sampled
batch. No probability of solving a puzzle is inferred from this order.
[Hosted checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51995293867)
exercise late rejection, all-invalid telemetry, changes in measured probe
cost, the equality boundary and both cache identities.

### What the working-width rule measures

The [frontier contract](../../ARCHITECTURE_NEED.md#L467-L481) distinguishes
memory admission, full-step execution and a working-width policy. The
automatic choice starts from inference. One full caller-bounded batch
per rank covers the bootstrap curve. Use the fastest verified inference
cohort for admission and recalibrate on the admitted width. The separate
low-level capacity-only probe is unsuitable for selecting that initial
winner because it can stop after the first admissible small batch.

For a full layer let T(K) be the median slowest-rank duration and let
h = floor(K/2). The legacy policy compares parents per second,
R = (K/h) T(h)/T(K). It keeps K when R ≥ 4/5. At even K this is exactly
T(K) ≤ 2.5 T(h). The factor follows from a throughput requirement.
Timing observations alone cannot derive a solve-quality threshold.

The [older paired measurement](working-frontier-20261026.json) used a
trained MLP with CUTLASS on two RTX 3060s. The inference batch was 5,120.

| Parents | Median full layer | Parents/s |
| ---: | ---: | ---: |
| 19,994,624 | 33.6795 s | 593,673 |
| 39,989,248 | 68.3022 s | 585,475 |

Here T(K)/T(h) = 2.0280 and R = 0.98619. Any floor below that retention
would make the same decision. The observation does not distinguish 80%,
90% or 95%. Total calibration took 1,177.89 s, including other work.
There is no paired solve probability in this record.

The [permutation counterexample](width-and-success.md) shows why
throughput alone cannot order widths by solve success, even for two beams
of 1.5 and 3 billion states. It uses six generators and 150 positions.

A general width decision needs a stated objective.

- To maximize the number of states that can actually be carried, return
  the largest admitted width with a verified full layer at the chosen
  inference batch. A large throughput loss is useful information and
  need not disqualify that width.
- To solve within a wall budget, compare the probability of a replay-valid
  solution by the deadline, including setup, execution and failures. Use
  the same start population and charge any calibration a caller would pay.
  Wider beams can keep additional parents whose children later displace
  the narrower beam's path. Solve quality need not increase with K.
- With timings only, report the measured width and time pairs. A choice
  about success probability would require outcome evidence or an explicit
  model of the missing relationship. For a first search, the final depth
  and result are unavailable at the moment of choice.

The shipped `max` contract still uses the four-fifths floor. Each comparison
requires a fresh half-width cohort under the frozen profile. A cached
smaller width cannot authorize this decision. The reported retention
range divides the smaller timing band's endpoints by the opposite
endpoints of the larger band. It shows whether the decision could change
inside the measured bands. No joint probability or quality assurance is
implied. Numeric beam widths bypass the policy completely.

The downstream clock starts after the initial inference sweep. Native
admission, repeated maximum-width calibration, optional comparisons and
the half-width check draw from one budget. On the Python path the optional
decision subtracts the first required half-width run's predicted inference
cost before pricing more probes. Its estimate uses the lower endpoint of
the observed isolated time per parent, the half-width population, one
warmup and five timed steps. This is a planning estimate. It cannot ensure
the half run will fit, since startup, growth, contention and downstream
work are still unknown.

[Python adapter checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51991443119)
exercise a misleading cached result, the half-width launch, equality and a
changed profile. [Rust and Python checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51992246727)
cover the inference bootstrap size, device capability routing and the
working boundary. The 128-rank case validates arithmetic on a CPU.

### Observed GPU search and control-path validation

The [version 2 GPU run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51959426836)
used the public adapter with a trained transformer and residual MLP ensemble
on two RTX 3060s. It completed 64 depths, 60 full, at K = 65,536. No solution
was found in the depth budget. The baseline reached both workers, with
a 4.925735 s median full layer. The post-build call took 429.681 s including
127.768 s calibration, of which 85.647 s was inference calibration. The
reference cohort took 35.840 s. A proposed one-shard cohort was priced at
35.842 s and skipped. There was no second observation or measured speedup.

Under the recorded reciprocal/flat/proportional scenarios, the largest
time ratio implied by the price and upper cost is about 1.01427. Even a
perfect choice in the favorable scenario could recover only about 4.14 s
over H = 60 steps. This bound uses the information available at purchase time.
The final count of 60 full steps was observed only after execution.

The [version 3 public call test](../../integrations/cayleypy_native/tests/test_bayesian_selector.py)
compares the same H after different earlier terminal results. At H = 127
the cold call abstains. One earlier early solve yields zero credit. One
earlier 127-layer execution forecasts 95.25 layers and the measured winner
reaches the worker. A separate test has a positive net value at H but a
negative net value at expected exposure. The preceding GPU timing belongs
to version 2.

A [version 3 public call](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51996585220)
used the same trained task, a batch of 8,192 and no previous evidence.
The verified control took 33.060 s, calibration 118.417 s and the entire
post-build call 401.833 s. Both workers ran all 64 depths, including
60 full steps with a median of 4.66324 s. It exhausted the search budget
without solving. The cold decision bought no optional trials. The next
full-step control was rejected. Its measurement constructor sets the
correctness and memory flags only after validation, leaving a reported
thermal or external power-brake event as the rejection condition at
that line. The earlier inference readings alone cannot tell which event
occurred. The incomplete pair supplies no reuse comparison.

[Controller tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52000511821)
now cover a different GPU in the cohort and an event in a valid cohort.
The Python component, requested-width and half-width probes preserve the
sampled evidence before rejection and verify expected identities, both
endpoints and intermediate reads. A missing sample set is insufficient.
[Driver parser tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51999847887)
preserve finite fractional Celsius values and reject non-numeric or
non-finite values on both Python and Rust paths.

Hosted checks covered [64 adapter and PyO3 cases](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51963671491),
[12 Rust cases](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51964042597)
and [66 adapter cases including component pricing](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51965248392).
The sets overlap. The [first public integration run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51970150917)
also showed that the general deadline alone let one stuck trial consume all
the remaining time. The [revised public integration cases](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51970755526)
exercise both a binding trial allowance and a binding outer deadline. The
real Python scheduler obtains the same alternative under three simulated
conditions. A prior early exit and an expensive rank startup each suppress its
admission. With positive exposure and affordable startup the component owner
opens and closes once, the measured full-step winner reaches dispatch, and
CayleyPy replays the path. These cases use a simulated native process.

### Earlier control-path evidence

The [hosted CPU run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51936553549)
for version 1 passed 27 tests including the PyO3 receipt validator. In the original public API fixture,
K = 16, d = 3 and touch radius 2 gave H = 0 at depth 5 and H = 127 at depth
132. Only the second call measured the challenger. The selected environment
reached the runner boundary and CayleyPy replayed the returned path in both
cases. A separate two-rank fixture reverses the ranking after contrary evidence.
Timings and the worker were simulated. This establishes control flow, without
establishing real GPU savings or race freedom.
