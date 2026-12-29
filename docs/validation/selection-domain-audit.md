# Automatic beam width and the cost of choosing a schedule

[The matched single-arena series](../../test_results/owner-ordinal-20261229/README.md)
retained 215,000,638 ordered links in all three storage runs. Both
ordinary max calls expanded 111,466,308 parents using one arena and
the admitted concurrency. Allocation recovery took 24 startup observations.
At the smaller paired K the pre-existing bank overlay made two arenas
cheaper by 144 MiB per device.

[Fixed-width storage and a subsequent public max](../../test_results/owner-frontier-20261229/README.md)
reported a 638 MiB lower sampled peak per GPU at K = 37,481,794 with
matching ordered history. A separate public call expanded 90,594,610
parents. Both independent CUDA tests subsequently ran in the
[paged solution series](../../test_results/owner-solutions-20261229/README.md).
The earlier activation preserves its own auxiliary build failure.

[One physical series across three revisions](../../test_results/owner-reuse-20261229/README.md)
reports the ordinary maximum, a pressure comparison, direct input
projection and an independent rotation replay on the same two devices.

This audit covers a single-root permutation search in the
[CayleyPy adapter](../../integrations/cayleypy_native/multigpubeamsearch/backend.py),
its native C++ and CUDA runner and the companion Rust controller. It does
not certify a CNOT problem, TPU implementation, model quality or a new
multi-node topology. Unless otherwise stated, paired GPU observations used
two RTX 3060 devices on one host. Timings refer to the measured revisions.

## What max chooses

The input `beam_width="max"` supplies a positive K to ordinary execution.
An explicit K remains exact. Alignment changes physical allocation. It cannot
increase K. Larger selection or merge work at large K is part of the task.
The public default has no comparison against half width.

1. Inspect the move permutations, start, depth available before a solved
   neighborhood, physical state size, ranks and devices. Bound the number
   of distinct states in a single layer. Read the actual inference model
   and measure the slowest-rank service for representative parent batches.
2. Bound storage by at least one current state and two 32-byte metadata
   banks per local parent. Enforce the local uint32 target index. A planner
   session asks all ranks for a complete layout with the measured inference
   reserve, scratch and communications. Use the smallest memory snapshot.
3. Preserve the ordinary pre-budget sort lanes and physical rings. Require
   the measured grid capacity target described below and the configured
   inference concurrency. When a graph bound limits K, try that ceiling
   first. Otherwise bisect the bracket. Retain only admitted integer widths.
4. Bind the inference evidence to the final K. A change of verified batch or
   reserve reopens admission. A complete live cohort with identical actual
   work can be reused during the call. A cache entry by itself never proves
   that a new native layout fits.
5. Apply ordinary admission, optional tuning, owner policy and search. Count
   a full step only after all ranks actually expanded K parents. Early success
   requires replay and can occur before any full layer.

The [resolver](../../integrations/cayleypy_native/multigpubeamsearch/maximum_beam.py)
reports a tested lower estimate. A change in the discrete layout may restore
feasibility at a larger width. `search_complete` closes the tested bracket.
`global_optimum_proven` requires admission of the independent ceiling. Even
then a width bound alone says nothing about solution quality or the optimal
wall time among all programs.

## A graph bound that needs no enumeration of the state space

The [capacity calculation](../../integrations/cayleypy_native/multigpubeamsearch/permutation_frontier.py)
bounds products of moves from one fixed start. Every prefix in a pruned
search is also a word in the unrestricted action. Appending a fixed move
injects one unrestricted exact-depth layer into the next, because every
move is a bijection. A bound for the last unrestricted layer therefore
covers all earlier layers. This argument needs permutation moves and a
single start.

- Within a position orbit, copies of a label are indistinguishable. A
  finer partition identifies positions mapped to one another by the
  different generators and closes those identifications under one reference
  permutation. All moves then induce the same permutation of blocks.
  At a fixed depth each block has a determined source block. The product
  of the block multinomials bounds the layer even for coupled actions.
- For a reference move a, every word of length d is in H a^d. H is generated
  by conjugates of g a^-1 by powers of a for the input moves g. Triangular
  sifting stores representatives by the first position they move. The product
  of the partial row sizes is a lower bound on group order until closure.
  If that product reaches another ceiling, stop and retain the other ceiling.
  Only a closed table can lower the bound via the group order.
- Collapse equal permutations for counting. Remove identity letters and
  adjacent inverse pairs. Let m count the remaining distinct generators
  and p count letters whose inverse is present, including involutions.
  If T is the number of reduced spellings and E the number ending in a
  particular paired letter, initially T = 1 and E = 0. Every paired letter
  has the same count by induction. At the next length E' = T − E and
  T' = p E' + (m − p) T. Sum all reduced lengths up to d when an idle move
  exists and only lengths of the same parity otherwise. Extra spellings
  can overcount a product. For commuting generators count multiplicity
  vectors as an independent bound. Only test commutation if that can help.

For LRX with three distinct moves and both inverses present, each nonempty
reduced length j has 3 × 2^(j−1) spellings. At depth 20 this yields
2,097,151 in place of 3,486,784,401 raw words. The
[finite-layer check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52124402897)
also covers partial inverse lists, identity actions, repeated moves and
noncommuting products. No runtime move, tie key, history link or path is
removed by this counting rule. The standalone Rust calibration request
without a horizon receives the time-independent bound through
[the adapter](../../integrations/cayleypy_native/multigpubeamsearch/rust_control.py)
when the start is available.

The last publication can be larger than any layer read by inference. The
[expansion domain](../../integrations/cayleypy_native/multigpubeamsearch/inference_domain.py)
bounds the latter at depth D−1. For a publication with N states, differences
of consecutive ceil(rN/W) give at most ceil(N/W) parents per rank. An
explicit user width stays intact. The observation also needs a simultaneous
pair of Stream 3 partition arrays with one 32-byte entry per candidate
and the state storage. The scalar scoring factor comes from each validated
member, even when the ensemble result has one column per move.

## Work from one GPU instruction to a full layer

| Scale | Constraint or observation | Effect on selection |
| --- | --- | --- |
| Operand and register | A different floating-point reduction can change an integer score even when most examples match. | Check complete emitted keys at tails as well as full batches. The final-token shortcut failed this check. |
| Warp and block | Packed input projection preserves the accumulation order for a row. A parent-hash delta saves reads but adds shuffle and control work. | Measure packing at the actual batch and rank. Retain the direct hash path after the full-layer comparison below. |
| SM and grid | The compiled Stream 3 marking kernel exposes resident blocks per SM. Occupancy is an upper bound on resident work. | Use the largest per-rank work requirement for a common staging target, limited by available submissions and legal capacities. Validate by timing the full layer. |
| Device | Parent transactions, aligned shards and physical ring owners have different lifetimes. | Cap automatic rings by real rounds. Clear temporary allocations and peak counters between eager calibration shapes. Live candidate banks cannot be spent twice. |
| Rank and host | The selecting owner, parent source and destination of a winner are different roles. Stream 5 receives can be skewed. | Keep the exact global order and capacity checks. A low average byte count cannot prove that each receive fits. |
| Job | The slowest rank and exposed synchronization determine time to the next usable frontier. | Charge readiness of history, control calls, search and preparation separately. One completed search contributes one observation to the work forecast. |

For local parent capacity P = ceil(K/W), parent batch B and T submissions per
group, a layer can issue at most ceil(P/(B T)) groups on any rank. The
[ring allocator](../../src/config.cpp) starts with one transaction for a
single group and two for independent groups when the limits permit. One can
feed inference while the other drains through the downstream streams. Further
queueing is a question for observed service times and the cost of testing it.
Real group count, host indexing and graph lifetime restrict any proposal.
The [host check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52423006572)
covers the native planning rules. Residency predicts possible concurrency.
Measured overlap requires a running layer.

The [diagnostic estimator](../../integrations/cayleypy_native/multigpubeamsearch/beam_geometry.py)
now searches intervals with the same aligned slab. At fixed slab size and
staging, banks and histograms grow with the number of shards. Only the first
N positions of each interval can contribute to the cheapest N. No 128-shard
cutoff, three-row shortlist or 20% memory window is required. This is a lower
bound on named buffers. The real planner still computes its full allocation.
For a linear consumer with service time α + βQ and arrival rate λ, stability
requires λ(α/Q + β) < 1. The helper uses this strict inequality unless the
caller supplies a lower utilization target. It makes no claim about burst
latency or a bound on a finite receive queue.

## Which choices reach the selector

### Semantic limit on timing comparisons

Native admission may choose any feasible initial logical shard count S. Both
[pressure](../../cuda/stream4.cu) and [final selection](../../cuda/threshold.cu)
consume the last equal-score seats in donor and shard order. At W = 2, hashes
{lo = 5, hi = 0} and {lo = 17, hi = 0} both map to rank 0. Their shard
indices are (0, 1) for S = 2 and (2, 1) for S = 4. With one tie seat the
winner reverses. A final re-sort cannot restore an earlier discarded row.

A timing comparison keeps the admitted S. The [adapter](../../integrations/cayleypy_native/multigpubeamsearch/adaptive_profiles.py)
and Rust controller still vary the physical sort slots, staging, queue length
and aligned flush. A cached result must match the current control. This
preserves the existing ordering given the same ranks, placement, exact
candidate keys and inference partition. It gives no proof that a hash
identifies an arbitrary state injectively.

The Python [candidate builder](../../integrations/cayleypy_native/multigpubeamsearch/adaptive_profiles.py)
uses signed CUB lengths, row and index widths, live banks, histograms,
pending and transport storage. It includes joint shard, lane, staging
and flush changes. A scalar MLP consumes child rows, so a change of outer
batch would change its numerical inference problem unless grouping is
supported. The [filter](../../integrations/cayleypy_native/multigpubeamsearch/profile_heuristics.py)
eliminates duplicate execution settings. The old service-ratio split,
label priority and fixed challenger quotas no longer select the domain.
The resource calculation is a necessary bound. The proposals include
representative scales and job-count transitions, not every possible
integer schedule. The [Rust standalone proposal builder](../../rust/beam-core/src/profile_policy.rs)
has its own hardware and service seeds. These two domains can differ.

A [work observation](../../integrations/cayleypy_native/multigpubeamsearch/forward_work.py)
is a completed search with the same graph, start, scorer, actual K, stopping
policy, executable, batch, device cohort and placement settings. Let N be
the number of prior calls, P the number reaching a full layer and L their
total full layers. For P > 0 the expected number is

    ((P + 1/2) / (N + 1)) × (L / P).

The first factor is the Jeffreys posterior predictive mean for reaching a
full layer. The second is the empirical mean of positive exposure. One call
with 60 full layers gives 45 under this model. The scheduled depth alone
cannot provide this expectation. Without a positive duration the selector
credits no optional benefit. This conservative policy can delay discovery
on a first long search. An explicitly requested full control still runs.

[Component acquisition](../../integrations/cayleypy_native/multigpubeamsearch/component_purchase.py)
charges the observed admission and launch wall. With a full-step objective
it credits only branches where the follow-up comparison can be purchased.
A stored reference saves a measurement if no comparison is useful. A switch
requires refreshing the control and pricing the alternative again.
[The full selector](../../integrations/cayleypy_native/multigpubeamsearch/bayesian_selector.py)
allows proportional response, hidden service and reversed response.
Jeffreys half-counts are per response class. The choice of classes still
models uncertainty imperfectly. It cannot certify arbitrary phase changes
or extrapolate GPU speed to another host.

Grouped ensemble slots can reuse a measured inference partition only if
every internal boundary falls on a microbatch boundary. One outer slot
holding the largest rank has no internal boundary. Terminal history binds
the actual start, folded-input projection and partition. Each complete
resident request contributes its actual duration, while only a fresh
admission contributes to the estimated price of another admission.

### Crossing the initial inference scale

The normal adapter asks for one verified control. Start at a complete
dispatch over the actual probe envelope, or a compatible shared proposal
when one exists. After an allocator rejection, halve the number of parents
rounding up to cover the larger half. These are feasibility fallbacks.
A timed comparison never inherits a position in that sequence. The
[installed wheel and Rust checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52430776304)
exercise this separation and the ordinary cold, warm and reuse calls.

After K is resolved, [acquisition](../../integrations/cayleypy_native/multigpubeamsearch/inference_purchase.py)
uses the history of an executed plan, even on control cache hits. Eager
helpers can measure the actual residual launches. Earlier helpers can
transfer matched groups with common residuals on every active rank. A fixed CUDA graph can also shed padded rows at
the same number of dispatches.
Price the available experiments before choosing the highest positive
expected saving after cost. Missing duration or cost does not grant a trial.

A paired observation at the same workload supplies a measured interval
gap and one categorical observation. Without one, the aligned scenario
assumes service proportional to dispatches, or to padded rows. It subtracts
the observed spread. Hidden and reversed responses retain the current
plan. The reference prior on these three directions is a modelling choice.
A single timing cannot establish a hardware response curve. The service
forecast is capped by observed full-layer duration. One startup is shared
by both members, each requires its own warmup and timed repetitions.
The comparison reuses the same executable and leases the same ranks.
Charge wall time for execution, collection and re-admission.

The [controller](../../integrations/cayleypy_native/multigpubeamsearch/inference_extension.py)
reconsiders the remaining experiments using observed costs and responses.
A faster challenger must separate from the incumbent, agree on all sampled
integer keys for the root, common workload and tested tails, keep the
incumbent projection and pass fresh memory admission at K. Earlier winners
remain available on capacity failure. Both native interfaces accept one
ordered pair per request. A cached measurement never transfers the
economic decision. These checks neither prove identical neural keys for
unobserved states nor guarantee a faster complete layer.

## Measurements and decisions

The [public tables](../../test_results/owner-exchange-20261226/README.md)
record the revision and the comparison boundary. The primary metric below
uses the maximum across ranks for each completed full depth.

### History transfer at a fixed partition

On a [two-rank Hamming run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52423376813)
the history transfer changed from 64 bytes to four bytes per remote record.
Across the nine depths of the same K = 2,097,152 job, total logical peer
payload dropped by 328,153,756 bytes (26.45%). The two paths already used
the same four-byte D2H records. Warm full-layer medians were 3.66066 s and
3.60251 s, with 198.571 ms and 120.199 ms of host finalization. The
steady-layer difference is 1.59% in one comparison. The input used heavy
score ties and no trained inference. The two ranks reproduced the same
ordered backpointers. The separate path fixture included 15 cross-rank
solutions per arm. See the [data and limitations](../../test_results/owner-exchange-20261226/README.md#history-transfer-and-physical-admission).

The same executable completed CUDA setup with an 8,837,618-byte residual
on each rank at K = 79,405,056, with five logical shards, six staging
slots, two rings and one concurrent sort. It selected eight-byte history.
A subsequent NVML initialization error preceded timing of that full layer.
After correcting sampler lifetime, the [second run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52426466786)
again admitted this width. [Retained rank diagnostics](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52429513164)
show a placement span coverage failure before a completed large layer.
The fix carries the remaining birth histogram across stripes and validates
any intermediate mixed stripe directly against the selected records.
The old check combined several failure cases and cannot identify the corrupt counter.
Physical startup and actual steady execution are separate observations.

### Same width, two staging sizes

The [large trial](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52121731191)
used LRX on S120, reversed permutation, Hamming scores, one frontier arena
and birth placement. The ordinary call ran first. The control reused the
same verified inference result and pinned K = 72,384,454, B = 8,192,
9 shards, 4 sort slots, 16 physical rings and the same flush setting.
The marking kernel's measured resident work was 43,008 candidates per
rank. Each submission offers 8,192 × 3 = 24,576 candidates. Two submissions
cover one resident wave. This measured geometry supplies a reason for
trying two. It does not impose a two-slot minimum on another graph.

| Measurement | Ordinary, 2 slots | Control, 1 slot |
| --- | ---: | ---: |
| Completed depths | 36 | 36 |
| Full depths counted | 7 | 7 |
| Median full depth | 8.23716 s | 9.39587 s |
| Entire call after preparation | 89.219 s | 93.270 s |
| Of which calibration | 7.111 s | 1.635 s |
| Sampled peak per GPU | 12,139,495,424 B | 12,074,483,712 B |

The two-slot run took less time at all seven paired full depths. Its median
was 12.33% lower at a sampled cost of 62 MiB per device. The cold call took
309.810 s including 220.590 s of preparation. The 27 width probes used
1.439 s inside calibration. The one-slot arm had a warm inference cache.
Separate wall times therefore describe the actual calls, with different
setup costs. Neither solved within the requested depth. The comparison
does not establish ordered frontier equality for this large input or isolate
the speed of the later ring-count change.

The same job compared twelve MLP batch sizes per device with one unchanged
helper. Two persistent processes took 3.819 s against 24 independent starts
in 22.604 s. Both selected 8,192. All 208,704 emitted integer keys agreed.
This is a 5.92× ratio for the sweep. The later export-to-CMake mistake
failed the overall workflow after these measurements. The failure and
its stage are retained in both tables. The different
[older ordinary run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52013592528)
provides context only. A different K and host cannot establish a speedup.

### Automatic inference scale at the same width

[One comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52135492038)
on two RTX 3060s used the same release binary, reversed LRX on S120, a scalar
native Hamming MLP, birth placement and one frontier arena. The first search
requested automatic width. The second fixed the resulting K = 72,622,080 and
restored the earlier 8,192 parent batch ceiling. Neither found a path within
36 depths. Each reached seven full depths (29–35).

| Per search | Automatic | Limited |
|---|---:|---:|
| Parents per submission | 14,336 | 8,192 |
| Candidates per staging slot | 43,008 | 24,576 |
| Slots admitted / required for measured grid | 1 / 1 | 1 / 2 |
| Median full depth, s | 16.4864 | 16.9784 |
| Sum of seven full depths, s | 167.9409 | 167.1308 |
| Sum of all reported depth maxima, s | 204.0757 | 204.1064 |
| Calibration, s | 6.530 | 47.946 |
| Wall after shared preparation, s | 235.049 | 308.075 |
| Maximum sampled rank memory, bytes | 12,137,922,560 | 12,089,688,064 |

Shared preparation cost 242.125 s. The control lost a staging opportunity
at fixed K. It cannot establish whether two slots at 8,192 would be slower.
A roughly 70 s outlier affected both ranks in each arm at different depths.
Search totals are effectively tied. The wall gap also contains setup,
different controls and run order. A subsequent equal-cohort probe (2.459 s)
agreed on all 233,484 keys at the tested sizes. The original probe omitted
a remainder of the smaller partition.

[Replaying the recorded measurements](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52141184575)
retained both original decisions. Given only one finished request and seven
full depths, the next identical call has an estimated 5.25 full depths and
a ceiling of 19. The proposed 28,672 trial was priced at 7.354 s for 0.075 s
of expected benefit. No such GPU trial was run. The estimate is conditional
on the replayed model and this call history.

The placement rows recorded 60,320 remote state publications and 254,164,286
remote history records across these seven depths in each arm. With this ABI,
16,266,514,304 of the automatic arm's 39,956,558,880 accounted peer bytes
were history. Direct four-byte words would remove 38.17% of those bytes with
identical routing. A time comparison must still account for overlap and the
cost of indexing. See the [tables](../../test_results/owner-exchange-20261226/README.md).

### Other observed boundaries

| Run and input | Paired observation | Conclusion |
| --- | --- | --- |
| [Trained Cube555 ensemble](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52000314251), K = 65,536 | Repeating the control took 319.843 s overall, reusing its evidence took 285.625 s. Calibration took 36.812 and 3.807 s. | Median full depths stayed near 4.60 s over 60 layers. Skipping unnecessary work saved call time. Neither run solved. |
| [LRX projection](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52008744048), K = 36,249,600 | Original 6.22659 s, packed 3.42463 s, packed with parent hash delta 3.91935 s. | Preserve selection by actual rank and batch. Hash delta lost against packing alone. |
| [Cube555 FP16 categorical input](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52005351617), K = 524,288 | Dense int64 plus cast 11.60405 s, direct destination dtype 3.31093 s. | The measured path reduced sampled peak by 840 MiB summed across two ranks. This used a scalar Hamming model. |
| [Two-bank combination](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52011202670), K = 36,249,600 | Sort 8.72821 s, merge 8.50519 s. The sort trace includes a 30.4233 s layer. | The small median difference and tail prevent a general promotion. |
| [Transformer last-token change](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52009418515) | Across two ranks, 754 integer keys changed on one- and thirty-parent tails. The 8,191 and 8,192 cases agreed. | Reject this change for exact key preservation. |

The three CUDA layer comparisons in this table exclude the first full
depth. Their ordered-state checks used smaller K and separate short replay
cases. No such small check proves correctness on all large permutations.
The LRX boundary had 39,459,335 equal keys for 10,373,781 remaining seats.
Discarding threshold ties before applying the global ordering would change
that selection. A hash-only owner is a routing key. Exact state equivalence
requires either an injective key or a collision check. The current Hash128
contract does not prove injectivity for state spaces larger than 2^128.

### Where four fifths came from

The [historical policy](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/72f3ac0d02c448623f679c98b871ca836fa5779c)
retained at least four fifths of the throughput at half K. No paired solve
objective determined that choice. With even K this amounts to allowing
T(K) up to 2.5 T(K/2). The explicit `maximum_objective="working"` experiment
preserves the rule. The normal `width` objective never buys that reference.

The diagnostic below ran **after** ordinary search. The sensitivity ranges
combine timing endpoints. They do not have a simultaneous coverage claim.

| Input | K | Throughput ratio | Sensitivity range | Extra diagnostic |
| --- | ---: | ---: | ---: | ---: |
| [Cube555](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52006391978) | 58,386,432 | 1.003 | 0.862–1.066 | 74.12 s |
| [LRX](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52007195627) | 72,509,440 | 0.864 | 0.773–0.914 | 42.09 s |

The LRX range crosses 0.8. Neither test measured the probability of solving
at half width. Replacing the fraction with a different number would retain
the same missing objective.

## Independent finite graph and eager runtime

The [eager run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52126328750)
used the separate public `prepare_native` route for LibTorch. A permutation
rotates cycles of lengths 59 and 61 together. Its order is 3,599.
The two moves are inverse rotations. After d moves the exponents are
−d, −d+2, …, d, so at d = 127 there are exactly 128 possible unrestricted
products. This finite design tests the upper bound without relying on search
success. No shape or graph name was supplied to the selection algorithm.

The graph calculation took 0.020 s. One admission call took 1.505 s and
selected K = 128. Both ranks used B = 64, one staging slot and one physical
ring. The 8.686 s public call included 6.142 s calibration, following
220.287 s of preparation. The search found a five-move path and independent
replay succeeded. It observed zero full layers. This gives no measured
saturated-layer speedup. It illustrates the cost of a cold launch when the
true horizon is short.

Two long-lived eager workers also processed 32, 8,192 and 32 parents per
batch. The per-device allocator peaks were 22, 490 and 22 MiB. All 128 keys
from the repeated small request matched. Batch-invariance error was zero.
The test records its peak through the PyTorch allocator, separately from
the device-wide sampler used for the large staging comparison.

### Which reserves affect admission

The calibrated Torch path uses the larger of the runner's 512 MiB total
minimum and the largest rank sum of allocator peak and measured external
growth. The [launcher](../../tools/inference_footprint.hpp) corrects device
deltas for allocator changes. The native CUTLASS MLP accounts for its own
weights and scratch. An explicitly supplied reserve remains binding.

The [runner](../../tools/production_runner.cu) touches NCCL, tables and
suffix state, then attempts the production allocation and uploads graphs.
The [startup measurement](../../src/startup_footprint.hpp) charges the
unexplained live delta after crediting native allocations and only the
measured overlap with launcher memory. The cohort takes the largest rank
requirement. Actual setup of a changed layout is checked before deployment.
On a capacity failure the caller can retain an admitted layout for the same
K. Only automatic K permits width recovery. A successful startup cannot
guarantee future memory availability under interference.
[Cache and admission checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52424176979)
cover the controller decisions.

## Build and evidence boundaries

- [Public archive verification](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52135106142)
  downloaded the pinned native checkout on hosted Linux, verified offline
  extraction through the actual source resolver and matched the native input
  digest to the checkout. CUTLASS was an explicit path during this check.
  Normal wheel use prefers the bundled native sources.
- [Build input review](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52125632958)
  found bundled JSON and hashing headers missing from the runner key.
  A [CMake consumer](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52126247922)
  reused a built executable after a Python report edit and produced changed
  output after editing a header and then a compiler flag. The change saves
  a rebuild only with a retained compatible cache. A new host still pays
  the cold build. Toolchain identity covers configured programs and selected
  build settings. It is not a hermetic snapshot of every system library.
- [Admission and inference tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52127720231)
  reject a smaller measured parent workload even if every rank agrees with
  the others. The check applies to alternatives as well as the selected
  batch. Old data without a declared parent count can show within-cohort
  consistency only.
- An [installed wheel](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52121974537)
  exercised pressure and trace handling before the later ring and fallback
  changes. The large and short GPU observations above identify their own
  source revisions. No performance number here is attributed to an untested
  configuration.

## Where the inherited limits entered

The [history trace](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52128387123)
searched additions in the runner, native scheduler and adapter paths.
The links identify observed introductions in that history. A default in a
commit establishes its use. A performance claim needs a comparison that
isolates the setting.

| Origin | Evidence and consequence for today's ordinary path |
| --- | --- |
| [Sort slots and cadence](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/412ba8ec27ab93a05ba3261d80c149026d8189ca) | The original single-GPU record at K = 4,194,304 changed Stream 3 staging from 16 to 32 together with a refresh period of 64 shards. Time through depth 20 went from 189.306 to 115.334 s. This comparison cannot isolate cadence. The old four slots and 64-shard cadence were historical settings. Current planning uses the loaded kernel and a sweep of both banks. |
| [Memory headroom](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/9c92b782e2f27f804d8c5c808c6e5ead2647c53b) | The request was to derive buffers from K, rank count, available memory and batch. The implementation left 768 MiB outside each static budget. A rank with less free memory can lower the admitted width for every rank. The request supplied no 768 MiB bound. |
| [Shard reserve](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/f73cee074cdc2a83a48ec2f10dc3e673741cea6a) and [segmented receive](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/2ddabc452bef70c42cbe0d2a722869224ba7917d) | Local residency and simultaneous arrivals require writable space. The historical defaults were 1.25 times the logical shard and twice a send batch for receive storage. Current admission charges logical rows, local writes and the schedulable incoming segment, with flush floors and alignment. The exact combined-bank cut and a second write check handle pressure. |
| [Inference floor](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/cf07b57f4f0f6307098c0240b98a6472f67e9562) and [profile calibration](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/e9b07ab6647742f56855bbb4bf028eec503e79d8) | The runner requires at least 512 MiB of **total** reserve on the affected Torch path. The former adapter added 512 MiB on top of the peak and retained a separate 768 MiB. Measurements now supply both amounts above the total floor. Calibration also introduced the 8,192 default cap, 65,536 API limit, 10% relative MAD gate and 2,000 bootstrap draws. The seed 20261009 shuffles proposals to reduce order effects. A time limit can still make proposal order decide coverage. |
| [Eager ring pool](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/d474763bcd7dd1130f3f1fc33a902f89b3aa9fff) and [extension to other backends](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/3131764cc8aaf4e63fa2ab1604e152c912122189) | Bounding simultaneous graph executables avoided the observed allocation failures with enormous pools. The newer real-round bound can make a smaller pool sufficient. The earlier success at 16 leaves open which pool best overlaps work on a different device. |

Two older files contain literal truncation markers. The preceding
[architecture](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/0f4729b8a7d65fc1b4c41dfbccd83361e82044c0/ARCHITECTURE_NEED.md)
and [change log](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/25cc25d947a1b51d03b1b635f1d056f9a570099a/memory/CHANGELOG.md)
preserve earlier evidence. The text adjacent to the markers did not give a
unique matching splice in those revisions. These links preserve provenance
without treating an older snapshot as the current contract.

## Remaining policy assumptions

| Choice | Current basis and limitation |
| --- | --- |
| Inference proposals | The former 8,192 default and 65,536 API cutoff no longer delimit public calibration. The adapter computes model rows per parent and an initial device-dependent observation. The initial candidate covers the observed cohort. New comparisons target dispatch changes or fixed-graph padding. Interior optima and nonmonotone capacity islands can be missed. |
| Timing quality | Online selection uses every complete repeat's slowest rank. A timing improvement must survive any reweighting of the observed cohort. This can retain a slow reference after an outlier. The observed range is descriptive and cannot cover unseen operating conditions. Unversioned receipts and full-step timings require at least five readings. New component receipts use the minimum pair for observing within-profile variation. The MLP helper emits seven. |
| Default concurrency | Native Stream 4 uses loaded-kernel residency, concurrency support, physical shard rows and job bounds. The initial ring count covers feeding and draining within real transactions. Extra rings require evidence and a feasible deployed shape. |
| Buffer policy | The Torch total floor is a runner contract. Remaining admission uses measured peak, external growth and production setup. Shards charge writable credits. Pressure may cut the exact global set before the usual sweep of both banks. Multi-rank progress follows completed work. |
| Cold ranking | Lower bounds on waves per shard and waves per device, independent jobs and sort work rank feasible candidates. The resulting schedule can differ from the fastest measured schedule. |
| Device and topology transfer | A route, layout or geometry from a prior device is a proposal. Recheck legality and measure on the target if that can change the decision. A single physical host cannot establish InfiniBand performance, all-rank forward progress across nodes or a portable benefit from a different owner rule. |

The most consequential open cost in both new observations is preparation
on fresh machines. Reuse an existing verified build when available. Further
physical measurements are warranted when a target workload and its expected
remaining duration could repay that cost and change the selected plan.

## First optional component measurement

A paid component update requires applicable completed work before measuring
the baseline. Under a fixed CUDA graph, even the final partial packet pays
for a complete replay. Subtract its projected inference share from a
previous complete layer to forecast exposed downstream time. This estimate
can be wrong when stages overlap or the measured operating point changes.
It is neither a measured service attribution nor an upper bound on a
different implementation.

The cold model treats each active service as a possible dominant cost.
The symmetric categorical Jeffreys prior gives equal predictive weight to
each label before observations. Within each hypothesis, consider changes to
job count, unchanged time, and changed volume. Price the actual number of
transactions, including a first cold call, rank startup, a fresh challenger
and the final setup if the winner changes. A worse measurement earns no
switch credit and still consumes time. After the baseline, use the observed
service and elapsed cost to update the next decision. The component-only
path estimates savings. Only matched complete searches establish a wall
time improvement.

The paired protocol warms each actual operation once. Two following
readings are the minimum that expose within-profile variation. Adding a
reading cannot make overlapping observed ranges disjoint. This rule does
not make the range a confidence interval. Legacy variants retain their
independent minimum count. The transport probe measures one gross packet,
including the count collective and the deployed record width. Cyclic
balanced traffic is synthetic. It prices no extra skew waves, credit stalls
or host-side synchronization delays beyond the isolated service.

## Reuse through the public search

[Run 52431337327](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52431337327)
used the same build and two RTX 3060 ranks for both calls. The
untrained Hamming scorer, input 1020, K = 2,097,152 and depth 9 were held
fixed. Both calls exhausted the depth budget with four saturated layers.

| Invocation | Inference worker starts | Warm-ups per rank | Parents | Pipeline choice | Planning, s | Call, s |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Cold | 2 | 1 | 1434 | admitted control | 3.281 | 11.546 |
| Warm | 0 | 0 | 1434 | component calibration | 4.211 | 12.501 |

Build preparation took 267.559 s once. The first call had no applicable
work history. The next predicted three full layers and rejected both
inference challenges at estimated net values of −3.149 and −3.537 s.
The independent component calibration still ran. This pair establishes
reuse of inference measurements. It does not establish a total speedup
or validate later changes to prediction at partially filled widths.

In the separate large-width diagnostic, both ranks again admitted
79,405,056 at startup. Rank 1 exhausted memory on the first final request
radix sort. The byte model had only 768 bytes left on each rank. The
earlier failure in [run 52426466786](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52426466786)
was a stripe coverage check. No completed large layer time is inferred
from either failure. Both rentals were released.

## Shared host memory and projection validity

The old preflight reserved (local ranks + 2) GiB before it knew the
capacity, history layout or cgroup sharing. This entered with the
[ensemble runner](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/cf07b57f4f0f6307098c0240b98a6472f67e9562)
and [subsequently used local ranks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/e2f75771ed79de59cf87ff16b801980d5e1461fe).
With three slots and 39,702,528 rows per GPU, two ranks need 2,006,384,640
bytes for 8-byte disk copies and staging. With 32-byte copies this rises
to 7,723,548,672 bytes. The same 4 GiB check could reject an affordable
plan or admit an unaffordable plan.

For capacity F and S slots, charge S pinned copies in the actual transfer
format and S staging chunks of min(F, writer chunk) decoded entries. A
hybrid arena uses the remaining explicit budget after logical slots and
staging. Page registration padding is extra. Count a cgroup's outstanding
requests together and a private limit against its members only. Unknown
sharing uses the largest plausible co-resident requests. Check again
before allocating history slots, including on each resident activation.
Explicit caps and host headroom remain binding. These payload figures
exclude driver, file-cache and allocator overhead. A RAM-only search
emits conditional growth and pruning bounds without assuming that every
possible future layer will run. A concurrent process can still change
the live limit. See [host admission](../../tools/history/host_admission.hpp).

A cached comparison also requires the control's actual per-rank executors
and folded projection. Filter before ranking, including the second read
inside tuning. A changed control during measurement supplies no evidence
about the proposed alternative and cannot replace the previous profile.

## Large layer and native control

[Run 52438556236](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52438556236)
used one host with two 12 GiB RTX 3060 devices. It paid $0.072 including
staging and teardown. The benchmark took 513.540 s of the 1,644.26 s lease.
Release preparation took 269.863 s once. All scores below use untrained
Hamming. Newer commits with host RAM checks, CUDA group discovery and the
projection-cache correction have separate hosted checks.

| Cube555, input 1020 | Cold | Second call |
| --- | ---: | ---: |
| K, depth, saturated layers | 2,097,152 / 9 / 4 | 2,097,152 / 9 / 4 |
| Batch in parents | 1434 | 1434 |
| Inference worker starts | 2 | 0 |
| Warmups per rank | 1 | 0 |
| Calibration, s | 3.232 | 1.613 |
| Complete call, s | 11.478 | 9.845 |

Both calls exhausted the depth budget. The cold call lacked prior work
history. On reuse the projected net gains for the inference and component
probes were −3.127 and −1.022 s. Both kept the admitted control. One
ordered pair demonstrates reuse, without separating cache effects from
run-to-run timing variation. See `inference_reuse.jsonl`.

The separate diagnostic in `layer_admission.jsonl` held batch 273, six
staging slots, two rings, five logical shards and one active sort slot.
Twenty physical observations and 54 queries took 15.812 s. Including the
measured setup charge of 10,847,730 bytes, both ranks admitted 79,337,512.
The arithmetic model rejected the next integer for this geometry.
Each rank expanded 39,668,756 parents and received 39,668,756 survivors
at depth 6. The slower rank took 156.437 s. The worker took 186.532 s
including growth. Sampled peaks were 12,882,411,520 and 12,883,197,952
bytes, sampled every 20 ms. This is one completed layer near a fixed
schedule's memory limit, with no claim of a global width optimum or
complete solution at that width.

A second graph used the 30 positive odd shifts modulo 62 except −1, with
initial offset +1. Each run replayed all 30 solutions of length three.
The observed total parents per depth were 1, 30 and 31. Numeric K was
preserved even with fewer reachable states. See `native_admission.jsonl`.

| Ranks | Request | K | Batch | Solutions by rank | Launch wall, s |
| ---: | --- | ---: | ---: | --- | ---: |
| 1 | max | 31 | 31 | 30 | 0.606 |
| 2 | max | 31 | 16 | 15 + 15 | 1.404 |
| 2 | 62 | 62 | 16 | 15 + 15 | 1.204 |

These are short native correctness checks on a single physical node.
They do not measure multi-node performance or fix a tie order across
different communicator sizes.

## Synchronized positions at the publication and inference depths

Start by coloring each position with its label in the actual root. Refine
each color by the tuple of colors it sees under every allowed gather until
the partition stops splitting. Each move then induces a well-defined
surjection of finitely many classes and hence a permutation. By induction
every reachable state is constant on each class. Projection has the inverse
that repeats the class label on its positions. It preserves the number of
different reachable states at each exact length.

Keep the original word and block bounds and intersect them with the
quotient bounds. The relative group is generated by differences and their
conjugates. Projection commutes with products and inverses, so the relative
group on classes is a homomorphic image and its order divides the original
one. Only this image needs a group order computation. Apply word bounds to
the actual parent depth as well. GPU inputs, legal moves, costs, scorer
positions and the tie order remain unchanged. Distinct actions that project
to the same permutation still have their original search ordinals.

[Native and Python checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52443479801)
exercise eight identical 15-column tracks with one marker each and common
adjacent swaps. A single marker can reach any column at depth 14, with
surplus steps spent exchanging equal labels. The former product bound
was 15^8. The projected bound is 15. Adding an independent swap on one
track raises the long-depth bound to 225. These examples are tests of
the invariant. The algorithm has no track or dimension special case.

## Recover parallel work before reducing width

Stream 3 cannot launch the next owner exchange until the previous one
has been collected. Stream 1 inference can still fill independent rings.
For two ranks only one peer can send up to a transaction. Larger cohorts
already drain source-ordered waves. A shared Stream 5 slot therefore has
the same progress dependencies. This is a statement about available
overlap, without claiming identical time.

Keep the private layout if its staging, rings and sort slots meet their
pre-budget targets. Before accepting reduced overlap try the shared
workspace at the same K and inference batch. Preserve a previously chosen
logical shard count. Shared storage must recover the whole schedule to
replace an admitted fallback. When no private layout exists, only a
numerical K may also accept reduced parallelism. Explicit private and
shared settings take precedence.

Device library scratch can differ despite common free memory. The
[runner](../../tools/production_runner.cu) compares automatic layouts
before upload. A mixed vote retries on every rank with shared storage and
an already agreed logical partition. A second disagreement fails admission.
Startup, cache, optional proposals and execution retain the chosen protocol.
An automatically selected mode on one batch does not pin a different
inference batch.

[Native checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52445290686)
exercised mixed votes and compiled the CUDA entry point and memory test.
[Installed checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52445634439)
passed 56 tests for admission, startup, profiles and cache. The real CUB
workspace boundary and steady-state performance require a physical GPU.

## State identity, certified per root

The donor's Stream 3 groups by the full Hash128 key before any owner
exchange. A valid replay of the chosen paths alone cannot prove that
grouping preserved every distinct state. The ordinary permutation
[runner](../../tools/production_runner.cu) now asks a sufficient question
about the actual table and current start, including a changed resident
task. It publishes the answer as `native_metadata["state_identity"]`.

Write v(x) for the one-hot indicator at every (position, label) of x
over GF(2). Each gather is linear on these coordinates. The XOR of
the table entries is the linear map H to the two words of Hash128,
with zero padding. Begin with root r and keep witnesses x_i whose
H(v(x_i) + v(r)) are independent. For every generator applied to r or
a witness, eliminate its projected difference. If a new pivot appears,
add that child as a witness. For a dependent difference, verify its
relation in every original one-hot coordinate. Parity of label bytes
would be insufficient. At most 128 independent differences can enter,
so there are at most 129 times the number of moves to check.

If all relations hold, the affine hull through r and the witnesses is
closed under every generator. Induction places every reachable state in
this hull. Independence of the projected basis makes H injective there.
Only then can the runner emit `affine_injective`. This says nothing
about an unrelated external frontier, target membership outside the
orbit, scoring quality or solution optimality. An injected frontier,
failed relation or incomplete cohort gives `hash128_unproven`. The
selection contract is unchanged in that case. A relation can fail
without an observed pair of colliding states.

[The production table test](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52446871951)
proved identity for the permutations of eleven positions with rank 100
and 202 images. The full 150-position action declined after 227 images.
A zero table on distinct reachable states also declined. An independent
fixture with four distinct keys but a dependent affine projection did
likewise. [The installed adapter](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52446963755)
requires one consistent result per communicator rank in the current log.

## Pricing the recorded prefix

The same reusable measurement can answer two different questions. A paired
record compares the candidates on a full layer at the requested K. The
caller must decide whether a change will repay its cost over this start
and depth. An unchanged graph and K do not establish the latter.

For a fixed CUDA graph let p be the measured parent count per rank and b a
batch. An expansion with N parents on W ranks gives rank r exactly

    q[r] = ceil((r+1)N/W) − ceil(rN/W).

For each complete repeat i of a measurement, forecast the wall time as

    max over r of (time[i,r] × ceil(q[r]/b) / ceil(p/b)).

Take the range and median after this maximum. A rank with no work
contributes zero. For N = 2 and W = 4, ranks 0 and 2 receive one parent
each. Match the helper's device field to communicator rank. Physical CUDA
ordinals and arrival order do not identify the larger quota.

For example, at N = 33 and W = 2 the two quotas are 17 and 16. At b = 8
a 1 ms and a 2 ms device require three and two replays. At b = 6 devices
taking 0.9 ms and 1.8 ms need three each. The old model gave 6 and 5.4 ms.
The corrected comparison gives 4 and 5.4 ms. These are constructed times
that reverse the decision. [Installed adapter](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52463838621)
and [Rust checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52464077092)
cover this case and discontiguous ranks. The Python reader re-evaluates
a complete prior timing pair in memory and keeps the original receipt.

For each measured partial layer use N equal to the observed parent count.
Validate the actual rank distribution when recording the exposure. Include
launch-count transitions for both quota sizes among proposed captures.
Before a trial, apply the aligned response to each rank's measured dispatch
time. The dispatch model keeps time per replay fixed. The smaller-capture
model scales it by the ratio of batch sizes. After a trial, use its recorded
per-rank times and key checks. Average partial costs per completed search.
Forecast full layers separately from completed calls. Limit positive credit
to historically exposed time and keep the downside of a regression. For
eager execution only matching measured groups with common, cancellable
tails can transfer. Missing exposure keeps the control.

A [scripted comparison](../../integrations/cayleypy_native/tests/test_inference_extension.py)
on K = 17 has eight parents costing 12 ms in one replay, or 21 ms in two
replays of a six-parent capture. At full K the projections are 36 and
31.5 ms. On two layers with one and eight parents, they are 24 and
31.5 ms. The same comparison can therefore give a different decision.
[The installed controller](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52450034998)
exercised the change in both directions, with fresh and cached measurements.
These are arithmetic fixtures, independent of the measured GPU timings.

Opening an exclusive comparison closes the rank planning processes. The
first purchase must cover reopening them. From then on even retaining the
control requires that work, so the decision reserves time for it but no
longer treats it as an extra cost of switching. A cache read leaves the
original plan live. In that case a switch still has to repay admission.
The call reports total admission wall time separately from the final
admission used to estimate a future setup.

## Native input projection on a cold launch

For native MLPs without a supplied profile, [the runner](../../tools/production_runner.cu)
queries active blocks per SM for the loaded projection kernels before
snapshotting memory. Each thread computes the same four independent
accumulators per row in the same position order. The original block is
subdivided into groups that divide the block width and cover all hidden
columns. Query the shared bytes used by the actual kernel, including staged
parents that cross a block boundary. No benchmark search runs inside a K
admission probe.

[The schedule](../../src/folded_residency.hpp) keeps the SM coverage of the
captured grid and requires at least the original resident row capacity.
Among improvements in resident waves or active arithmetic warps, it
minimizes waves, then active warps, parent loads and blocks. A block
boundary repeats a parent load exactly when the next row index is not
divisible by the number of rows per parent. The final group may be short.
These counts describe the captured grid. They cannot predict every cache
miss, partial layer, or concurrent kernel. Explicit profiles retain their
own selection. [Host checks and NVCC](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52449863580)
covered dependence on shape, SM count, residency and occupancy limits.

## Reachable model inputs

The old probe advanced sixteen moves between samples. A single move of
order eight returned to the same state on every sample. Merely changing
the stride would leave a new periodicity problem.

[The adapter](../../integrations/cayleypy_native/multigpubeamsearch/autotune.py)
and [the Rust job](../../rust/beam-runtime/src/inference_job.rs) use a queue
of witnessed (position, label) pairs. The root witnesses one pair per
position. A gather g carries a label from g[j] to j independently of the
rest of a state. On finding an unseen pair, apply the actual move to its
entire parent, then insert every new pair in that row. Every row is
reachable. Closure of the queue implies coverage of each reachable pair
by induction along the moves. For N positions the number of rows cannot
exceed 1 + N(N−1). Stop earlier at the number of rows that fit the probe
or the smaller of two dispatches in a comparison. The two shapes score
the same prefix cyclically, beginning with the actual start on a bound
comparison. An ordinary Rust request without a pair uses the center.
A rootless diagnostic pair cannot promote a challenger.

This establishes marginal input coverage after exhaustion. A nonlinear
model can change a key on an unseen combination. The measured decision
remains conditional. The sample policy and actual row digest invalidate
the old cache. [Rust job tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52455446235)
checked a periodic generator, shorter periods and a changed start.

## Eager comparisons with the earlier group-only helper

Let b be the incumbent batch and t a larger proposal. The comparison
executes t parents. To reuse its timing on a peak of n local parents,
the sequence of dispatch sizes must split into whole measured groups
plus the same residual dispatch for both arms. At n ≤ b there is no
change. At n = t one measured group suffices. A larger peak requires
t divisible by b and n mod t ≤ b. A peak strictly between b and t
would introduce an unmeasured tail. A rejected projection previously
could still consume a paid trial.

Take the smallest changed peak m. Apart from the whole-layer case,
write t = kb and q = floor(m/t). Then
ceil((m−b)/(qb)) ≤ k ≤ floor(m/(qb)). Each interval has at most
two integers and there are O(√(m/b)) distinct positive quotients.
Check the other peaks for those candidates. When all earlier searches
ended below K, apply this constraint only to their observed peaks.
Apply the test to both quota sizes. Even if a common residual
cancels within each rank, it can change which rank determines wall time.
This derivation covers the candidates with fewer launches that are
usable under this timing model. It makes no optimality claim about
different unmeasured launch shapes.

A compatible earlier measurement inside a constant dispatch-count
interval can supply evidence even if a new probe there is not priced.
Inspect actual cache hints within the legal domain separately. The
same signature, matched keys, control projection, recorded exposure
and admission checks still apply.

## Packed winners and workspace lifetimes

Stream 3 retains the original candidate id. Stream 4 sorts full records
and eliminates duplicates under the existing identity contract. Do not
compress away the score or tie information until the global threshold,
equal-score allocation and survivor order have all been resolved.

After that decision, [a donor entry](../../src/final_winners.hpp) can
contain the local parent, parent rank, selection owner and move alone.
For a maximum local parent capacity P, W ranks and M legal moves, let
b(n) be the bit length of n−1. The required width is
b(P) + 2b(W) + b(M). The compact route uses a 32- or 64-bit word.
Every rank uses the same upper quota, including at uneven K. At K of
three billion, W of 128 and M of 30 this needs 25 + 14 + 5 = 44 bits.
The path retains the full record for wide history consumers and
diagnostics. A single rank has no distinct donor region.

The score histogram uses the slot's retired hash array. Each slot
reserves the same stride in the dispatcher and the component probe.
A count and a key fit in the old 128-bit hash stride. During a dirty
union the two counters follow the two index arrays in the value buffer.
Two 4-byte indices per candidate and two counters fit for every positive
capacity C since 8C + 8 ≤ 32C. The named storage falls from 124C to
100C before alignment and CUB temporary storage. Neither this difference
nor donor size alone predicts the realized peak. The deployed plan takes
the maximum of the simultaneous requirements for the live phases.

### Small frontiers can have larger messages than states

A reconstruction uses one eight-word send, W eight-word receive packets,
a four-word query and a two-word answer. The collected-solution path
needs at least one group of W+1 records. On a distributed launch, reserve
the larger requirement before exposing any suffix of the staging area
to retired survivor banks. The next-frontier view is still limited to P
actual states. The tracked-solution packet uses the history buffer at
a different lifetime and has its own packet floor. Neither floor changes
the logical history size or the width of a transferred link.

On two ranks with a single local 128-byte state, the next-frontier
view previously offered 128 bytes. A one-record gather alone needs
192 bytes, and tracing the path needs 240. At 128 ranks the latter
needs 8,304 bytes. These are message sizes calculated from the protocol.

## A failed key comparison is evidence only at a specific input

A paid comparison can displace a live planner. [The installed search
checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52460564203)
exercise the same ordered control and target on a repeated invocation.
Only after reading every required rank and tail, retain a counterexample
with the two different signed 32-bit keys, rank, batch, count, parent row
and move. Bind this observation to the current executors, reference
projection, workload and sampled rows. It is stored separately from a
verified timing. A verified matching profile takes precedence.

Use the counterexample to avoid reissuing that comparison before closing
the admitted planner. When the target may select a new folded projection
on its own, a difference in the target is insufficient for suppression.
A changed input, unreadable or incomplete output, or an expired deadline
does not create an exclusion. Other candidates and later controls remain
available.

## Solution capture is a page, not an exclusion

In a unique permutation frontier each invertible move has at most one
preimage of the target. A list of M slots covers every direct hit of M
moves. A backwards neighborhood, suffixes or a repeated input can have
more hits. The earlier default list of 1,024 entries was not a proof of
a bound. The first-mode host minimum could miss a better row. Collection
aborted on overflow.

The [page reader](../../tools/solution_pages.cuh) consumes a complete
list directly. On overflow the issued prefix of parents remains live.
After drain and before publication, run the same Stream 2 predicate on
the active logical map. Use the retired Stream 3 partition and hash ring.
Each invocation covers at most floor(min(partition rows, ring rows) / M)
parents. One candidate gives at most one hit. Saturate the capture count
instead of wrapping its index, then count the recovered rows in 64 bits.
The original stop flag and initial capture remain unchanged. An early
stop still covers only parents issued up to that point.

First mode takes the same minimum over the pages. Collection keeps the
next ordered page past its CPU cursor. Any record omitted from a local
next-K has at least K smaller eligible records ahead of it globally.
Ranks finish reading scratch before the same bytes carry the maximum
rank-local result count and the exchange. Only the actual maximum needs
padding. Multiple passes may be required for a large output or repeated
paths. The public output limit and replay still apply.

## Reusing a resident choice across starts

A worker has a resource identity shared by all starts of one permutation
graph. A width chosen because of the input orbit can be narrower than the
device permits. The same holds for the last layer of *parents*. Reusing
that decision without its conditions can silently pin a later request
to an inappropriate K or an unnecessarily small inference batch.

For example, identity and a cyclic shift on four positions have two
distinct states from 0101 after three moves, and four from
0011. Both pass the required label-multiset check. Neither the graph key
nor the installed Rust resource identity includes the root. An explicit
K stays fixed. The last expansion has at most two parents for the first
input and three for the second.

The [session](../../integrations/cayleypy_native/multigpubeamsearch/persistent.py)
now checks the [decision scope](../../integrations/cayleypy_native/multigpubeamsearch/resident_geometry.py)
before submitting another start. A bijection on labels commutes with
gathers and leaves both cardinality calculations invariant. When the
partition of positions changes, recompute only the relevant bounds.
Clip the publication bound by the original physical ceiling. A relative
block refines a position orbit since each generating edge stays in its
orbit. Multiplying arrangement counts per block therefore cannot exceed
the corresponding product over whole orbits. For expansion, intersect
the new parent bound with the ABI, devices, caller and resolved local K.

Keep the resident allocation if neither bound changes. If a non-default
batch was promoted on the strength of sampled score keys, a new root
changes the first row of those samples even for a pure relabeling.
Re-establish the decision in that case. Old device reservations must be
released before fresh admission. This does not destroy the shared build,
compiled kernels on disk or validated comparison measurements. The cost
is another preparation for those incompatible inputs. Reused profiles
describe their original preparation. A compatible warm request can
reconsider its plan before submitting work as described below.

## Eager launches on unequal ranks

A measured group P can be cheaper on every rank while the deployed
batch is slower. At K = 2047 and W = 2, the quotas are 1024 and 1023.
For b = 512 and t = 1024 the shorter rank pays for 512 + 511 or 1023.
A helper timing only P = 1024 has seen neither of the last two shapes.
The [installed comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52467601564)
keeps both P series fixed. Making only the short rank's 1023-row launch
slower reverses the choice, including after a cache hit.

The normal [buyer](../../integrations/cayleypy_native/multigpubeamsearch/inference_purchase.py)
includes launch-count transitions for each exposed rank size and
the first multiple of the control within each interval. A multiple can
avoid a separate full-batch timing. Previously usable complete groups
remain proposals. These are structural opportunities under a model of
cost per launch. Unmeasured shape-dependent kernel speed can differ.
A prior warm observation inside an interval is still eligible.
The pre-purchase projection uses the original dispatch cost of each
device. It charges additional timings on the original processes using
the larger of observed cost per row and cost per launch, plus the
measured setup outside the timed region or at least one warm launch.
These are forecasts in seconds. The actual elapsed cost updates subsequent
offers. A cold call without exposure pays for no such experiment.

For each batch use measured P directly when q = P. Otherwise write
q = fb + r. If b divides P, estimate one full launch by the time of
P divided by P/b. In the other case measure b when f is positive.
Measure r when it is positive. A layer on which both batches cover
all ranks in one eager launch has identical dispatch shapes and
contributes no prospective saving. Collect distinct required lengths
across the two quotas on each changed layer. Include each in the
score-key comparison and bind these sets in the cache. Where only the
partial layers were exposed, their measurements need not determine
a full-width winner. The [model](../../integrations/cayleypy_native/multigpubeamsearch/inference_eager.py)
uses them only on layers supported by the observations.

The existing key check warms each requested shape. Both [LibTorch helpers](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52467503775)
use the existing CUDA events and repeat count and include the extra
shapes in allocator accounting. The forecast sums separate launch costs
per rank and takes the maximum before summarizing repeats. Overlap and
input effects can change real wall time. Missing timing evidence cannot
promote a measured group as a full-layer gain. The [explicit Rust
job](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52467835396)
applies the same decomposition at K. The ordinary adapter prices partial
work separately. These hosted checks used compiled code and scripted
timings, with no physical timing claim.

For an older helper, let A and B denote the two group-time vectors
and u the unknown common tail vector. The difference between max(A+u)
and max(B+u) is between min(A−B) and max(A−B). Use the lower end for
purchase credit on an already observed pair and retain the control if the
gain cannot be separated. A tail with different dispatch shapes cannot use
this bound.

## Executor feasibility before calibration

For a standalone MLP, a scalar head scores children and a Q head scores
all moves of each parent. The standalone CUTLASS Q epilogue requires
eight-element accesses along a row. The eager readout accepts an
unmodified output dimension of MOVE_COUNT. Auto must make the route
feasible before a timing comparison can even be defined. The
[typed decision](../../rust/beam-runtime/src/inference_backend.rs)
passes one executor, profile and starting row budget to
[prepare_runtime](../../integrations/cayleypy_native/multigpubeamsearch/backend.py).
The previous backend-only PyO3 entry point calls the same decision.
Only clients lacking that capability need a source compatibility path.

The prebuilt sidecar describes a candidate. The shape, selected
architectures, executable, helper and recorded hashes are still checked.
The LibTorch loader now accepts an omitted normalization field as the
same identity transform used by the artifact validator. A malformed or
unsupported normalization remains an error.

The common deployed score reference remains unchanged for previously
supported inputs. SM80 is required for the ensemble CUTLASS path and
BF16. A standalone FP16 MLP can also use an explicit SM75 CUTLASS build.
Using a different arithmetic implementation would require compatible
score evidence before a speed comparison. Different rounding of a bias
can change a key. No timing winner is inferred from the route name.
The device-dependent row count is an initial proposal. The calibrated
slot, admission and memory evidence remain authoritative.

## Constructing inference proposals

A paid comparison and a cache promotion both require the incumbent's
completed work and observed cost. With these observations check indexed
pairs first, even when there is no budget for a fresh measurement.

For batch t against b, the shared work is max(b,t). Up to b the work
stays b and ceil(b/t) decreases. Above b the work grows with t and
ceil(t/b) increases. The base charge for process startup, warmup and
timed work therefore has interval sublevel sets. Observed costs and
additional eager shapes can only increase it. All exposed time at
probability one bounds the quote, using posterior expected full steps
and mean measured prefix per completed call. This is a bound on the
model's estimate.

Intersect that interval with time left after readmission and the caller's
budget before ranking actions. Start replay enumeration at the predecessor
to avoid creating a new plateau edge. Eager comparisons start above b.
Only fixed captures can save padding by reducing the batch.

The [installed check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52471212144)
used logical width 3,000,000,001 and scripted timings. A 1.625 s allowance
gave [256,768] for b=512 with 435 structural candidates. Cold and
insufficiently exposed calls skipped enumeration. No such GPU frontier
was allocated. The eager stopping reason was corrected and
[checked separately](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52471817747).

## Dependent position orbits

After merging positions that have equal labels after every common word,
take orbits of positions under the supplied permutations. For two such
orbits U and V, look for a surjection q from U to V commuting with each
gather g, and a function f on labels such that

    q(g(i)) = g(q(i))
    start[q(i)] = f(start[i]).

Induction gives x[q(i)] = f(x[i]) for every reachable x. One retained
orbit U therefore determines all of V in the capacity calculation.
The labels of V may be permuted or coarser than those of U. No physical
row, model input, move number, state key or history entry is changed.

Choose one point i in U. For each possible image in V, propagate q and f
along the generators. A disagreement on a position or label rejects that
image. The image of any total equivariant map is a nonempty invariant
subset of V and so equals V. All fibers have equal size by transitivity.
Thus V's size divides U's and V cannot have more colors. Visit orbits
in decreasing order of size, then distinct colors, then increasing least
index. A later orbit could determine an earlier one only at equal sizes
and color counts, when both maps are invertible. Composition lets just
the retained orbits serve as possible sources.

For this kind of dependence the test is complete after the equal-label
refinement. If for every word the label at j is given by a fixed function
of the label at i, two words sending i to a common position send j to
positions agreeing in color under every continuation. Those positions
were already merged. The position map is therefore well-defined.
This does not find dependencies on a tuple of several independent orbits.

Restriction to a retained union of orbits removes whole factors of the
arrangement product. Each discarded position can be reconstructed, and
the action on a discarded orbit follows from q. Thus restriction keeps
word relations even when colors repeat. Use it on both the last published
layer and the parent horizon. With n positions and m generators, trying
all images of one point per ordered orbit pair costs O(m n²), independent
of the number of reachable states.

The [installed and native check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52480376570)
used simultaneous adjacent swaps with an identity move. The Python
witness included a reversed copy and a coarser labeling. It gave a
ceiling of 12 and a two-rank parent bound of 6. Moving the marker so it split
a pair of equal labels broke the dependence and restored the ceiling of 24
without changing the color multiplicities. The C++ check exercised both
outcomes directly. These bounds concern the unrestricted action, with
no claim of having physically executed a frontier of that size.

## Recovery after a failed startup

The two [physical sizing traces](../../test_results/owner-ordinal-20261229/ordinal_sizing.jsonl)
each recorded 24 successful observations, including the first setup.
The failed K was still predicted to fit. The first implementation then
loaded every admissible interior proposal until the bracket closed.
The recorded final high-water mark does not say which upload established it.

During recovery a successful interior upload may raise a rank's high-water
mark. Revisit the refused width at the new charge. If arithmetic now
rejects that width or reduces required concurrency, use arithmetic for
the rest of the bracket, confirming the proposed deployment on all ranks.
When the refusal remains unexplained, keep the physical checks. The
planner never treats another K as evidence of a successful setup.
An invalid peer reply is an error in both branches.

[The installed adapter and native checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52484215670)
exercise both cases. The Python fixture starts at 45, observes an OOM at
60, measures a new maximum at 30, and next uploads 50. Rust checks two
child processes and the C++ test checks the native selector. This is a
change in allocation count under known conditions, with no measured GPU
speedup yet.

## Horizon of an explicit full-frontier trial

A caller with H forward expansions can first publish K at expansion H.
Use H plus the requested number of complete measurements, capped at the
uint32 runner ABI. Keep normal history and early termination. The extra
work belongs to the requested comparison only. It cannot change the search
depth or projected exposure used to price an optional trial.

An isolated calibration without H can use the caller's time budget,
requested saturated step count and the full uint32 depth range when the
runner advertises `caller-or-copy-slots-v2`. The protocol keeps pinned
D2H slots and stream events, skips the replay archive and reports
`calibration_history=copy_slots`. A stop signal ends the measurement.
This mode cannot publish a search result. Its timings exclude the CPU
archive writer. Legacy runners retain their actual depth limit of 64,
and the original fixed-fixture reader retains its 16-repeat ABI.

[Release compilation and the installed launch test](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52483502003)
exercised an odd cycle with moves +1 and −1. The 75th distinct position
at a single depth first appears after 74 expansions. The test calls
the native launcher with a CPU executable implementing that action.
The three other checks in that run hit an outdated test double. The
[updated fixture](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52484215670)
verifies the actual forward horizon at both inference and the explicit
working reference. No CUDA history timing was inferred from the CPU run.

## Disagreement between native rank plans

Common residency and memory bounds do not force CUB temporary sizes to
match across devices. A vote over independent local winners could reject
a width even when a different schedule fit every rank. A pinned or already
single frontier left no further retry.

[Admission](../../src/native_capacity.hpp) retains the single vote for
identical plans, the existing shared-slot retry and the joint failure
rules. With distinct local plans for the same arena and inference geometry,
each [native planner](../../cuda/runtime_config.cpp) can now name its
first feasible key at or above a lower bound. The order prefers complete
concurrency and then a private receive slot. The existing work score at
the preferred lane count precedes the remaining schedule fields. For one
shape, a larger feasible number of sort lanes comes first. Those lanes
repeat the same scratch allocation. The feasible lane interval and the
order cutoff can both be found by bisection. A fixed-width fallback keeps
the original concurrency target visible to max.

Begin without a lower bound. If the proposals differ, their maximum
is a lower bound for the first common member. At least one rank advances
and no common key is skipped. Retain the other nominations until passed.
The finite lists need not be materialized. Exhaustion is conclusive for
the generated sets, with no optimality claim over ungenerated shapes.
The same K, inference partition, explicit pins and any already agreed
logical shard count remain binding. Check the full layout protocol again
before returning an intersection. An unexpected peer error stays fatal.

[Two CPU processes and the release compile](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52485765757)
used the production planner, [synthetic rank scratch requirements](../../tests/native_schedule_intersection.cpp)
and a socket pair. The local staging sets {1,4} and {1,2} reached 1
while retaining the required resident wave, two rings and four logical
shards. The disjoint case refused the width. Lane limits 3 and 2 agreed
on 2 and retained a target of 4. Identical proposals cost one vote.
The exercise also injected a planning failure on only one rank. These
checks do not measure physical NCCL progress or cross-node performance.

## Repricing a compatible resident search

The [resident session](../../integrations/cayleypy_native/multigpubeamsearch/persistent.py)
used to record completed work and then call submit without consulting
those observations. A long sequence with the same resource identity could
therefore never amortize a new batch decision. Before submission both
owners now ask the [same selector](../../integrations/cayleypy_native/multigpubeamsearch/inference_extension.py)
for a quote. A quote cannot run a comparison or change an admission.

The unit of remaining work is the next requested search. Unknown future
calls get no credit. Use that root's posterior number of full steps and
mean total service at smaller widths, with unchanged runner, model,
devices, layout and stop policy. Another root that only used a prepared
group can use the observed price of that group's admission. It receives
no depth observations or service times from the first root.

Without new work the current allocation is ready. A replacement pays
for closing the group, preparing another control and admitting the
new choice. Estimate preparation from elapsed time minus the slowest
rank's terminal search time, excluding identifiable optional comparison
and extra admission charges. Use the transport's shutdown grace initially
and the measured close time after replacement. The grace estimates normal
shutdown and does not bound escalation. A paid comparison additionally
needs its process, warmup, measurement and key validation allowance.
The same rented cohort serves both actions.

If all exposed time could not cover replacement, skip even the pair
lookup. Otherwise prefer evidence compatible with the control's projection.
Keep a capacity refusal for the lifetime of that admission. Charge selection
wall time, retain live workers on missing evidence and check live memory
and score compatibility again through ordinary preparation on a positive
decision. An estimate does not authorize direct mutation of worker state.
The optional resident-decision.json lists the quote and deployed batch.

The [installed package](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52487583493)
kept a group after one full layer. A second call supplied two thousand
more full layers through the timing parser. The third reused the recorded
8 versus 6 pair at K=17 and released the old group before preparing the
new one. Both Python and Rust identities took this route. These are
scripted process receipts and times. They check the decision, its cost
and cache binding without demonstrating a GPU speedup.

## Necessary solution lengths before device discovery

For each position block B from the relative-action partition every gather
maps B onto the same successor block σ(B). Thus after d steps the multiset
at B is exactly the initial multiset at σ^d(B). On each cycle this is a
rotation of a finite word of multisets. The rotations giving the target
are empty or one residue class modulo the word's least period. Intersect
these classes, including shared factors of the periods. A word of length d
must work on all cycles at once.

The union of blocks on each cycle is invariant under every move. If its
labels are distinct, the target determines a unique gather on this union
and hence its sign. Repetition can make either sign possible, so omit
that component. Write s(g) for the vector of odd-permutation indicators
over the retained components, and a for any one generator. Composition
adds signs modulo two. At length d the required sign vector must belong to

    (d mod 2) s(a) + span { s(g) XOR s(a) | g is a move }.

One binary basis handles both parities. Intersect the remaining parity
condition with the rotation class. Test the positive interval ending at
the caller's max_steps, including any reverse suffix. The calculation
depends on positions, generators and label repetitions. It neither
enumerates states nor loops over the requested horizon.

The [dispatcher](../../integrations/cayleypy_native/multigpubeamsearch/dispatch.py)
handles zero depth and an already solved root first. An empty intersection
yields a negative result with the reason in goal_depths and no device
allocation or predictor call. A nonempty set only passes a necessary test.
It leaves the search depth, numerical scores, all original move labels,
the frontier width and replay unchanged. This analysis is for validated
permutation gathers, independent of the CNOT matrix engine.

The [installed check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52488842245)
covered a transitive action with incompatible block colors even at the
uint32 horizon, a two-step solution using a one-step touch suffix at
fixed K, coupled signs with and without repeated labels, and periods four
and six. Native launch was scripted. The public dispatcher, constraint
calculation and original-graph replay came from the installed package.

## Topology-specific candidate record choice

The [24-byte record](../../src/owner_wire.hpp) preserves the full hash,
local parent index, score and move. NCCL receive offsets determine the
sender. The decoded record and the allocated send and receive slots
remain 32-byte CandidateMeta. The byte reduction concerns only remote
candidate payload. It has no effect on the number of peers, counts or
the final request and response protocol.

During an explicit full-frontier comparison, the [owner selector](../../integrations/cayleypy_native/multigpubeamsearch/owner_calibration.py)
can price the compact format where every rank reports its support.
For measured transport T at fixed volume, the proportional-byte scenario
saves T × (32−24)/32. Shared-slot service uses the changed payload size.
This forecast does not establish the cost of packing, contention or
overlap. Keep the unresolved and adverse scenarios, price the complete
comparison and require separated whole-layer timings to switch.
The earlier [two-rank experiment](stable-owner-exchange.md#compact-transport-at-fixed-placement)
saved 25% of candidate payload but showed no layer speedup.

For a change to the wire alone, check equality of the actual allocated
bytes and execution geometry on every rank. A [separate pair](../../integrations/cayleypy_native/multigpubeamsearch/wire_evidence.py)
can outlive a decision to stop comparing unrelated schedules. Only store
a live reference and challenger with the same natural growth, approved
workload and all-rank timing coverage. Never load a winner flag or a
different topology as evidence. A component-only request performs no
additional search or fixture generation.

For each arm, subtract the sum of the slowest-rank layer times from
the observed measurement wall, clipped at zero. This estimates remaining
wall, including setup, growth and the first saturated warmup. It is not a
measurement of an isolated phase. Debit any increase without credit for
a decrease. Multiply the gap between the bottom of the raw timing range
and the top of the compact range by the predicted full layers for the
admitted raw plan. Require a positive balance after the debit and the
lookup cost. This economic transfer is conditional on the recorded
cohort. The current request still owns its native memory admission.

The [installed comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52491001490)
exercised the new choice on a scripted two-rank backend. The recorded
gain was 0.2 seconds per full layer and the extra time outside measured
layers was 3 seconds. One previous full layer retained raw, 201 over
two calls selected compact. Another topology, a different root and an
explicit raw pin did not inherit the switch. An incorrect record size
on a single rank invalidated the trial. These figures test selection
and the actual launch environment. They are synthetic timings.

## Stop a losing full-step pilot without truncating an eligible result

With a complete current control and a common K, let b be the smallest
slowest-rank time of its timed layers. The selection rule requires the
largest timed rank value of a challenger, divided by K, to be strictly
below b/K. A single reported t >= b rules this out under every extension
of the prefix. Monotone floating-point division preserves the exclusion.
The [native comparison](../../src/calibration_range.hpp) uses the same
decimal token as the log. It skips the warmup. Its vote dominates both
liveness values in the existing MAX. The final timed step needs no vote.

Only optional service and owner trials during isolated natural growth
use this bound. Reference refresh and successful comparisons still
require complete cohorts. A ring-only trial retains its signed evidence
model and runs the original protocol. On a stop, validate every rank,
the prefix, final sizes, telemetry, model and the actual crossing before
recording an exclusion. A failed timing never supplies evidence. A new
compact-wire exclusion supersedes a cached positive wire comparison.

Censoring can hide the distinction between an overlap and a slowdown.
Group service comparisons by the sign of the proposed proxy change.
Within that group, start with the same three Jeffreys half-masses for
proportional change, overlap and reversal. Every purchased observation
adds one sample of transaction cost and attainable switching value.
The cost includes setup and growth. For an excluded prefix the value is
zero against the reference or any already admitted faster incumbent.
No unobserved timing or direction is filled in. The price still reserves
a whole cohort in the initial scenarios. These are conditional estimates.
All measured winners need the same strict separation as before.

[Release compilation and the installed adapter](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52492878485)
exercised a two-process CPU fixture with the actual C++ token and vote
functions. Only rank one reached the boundary at receipt precision.
Reference, loss and win consumed 6, 2 and 6 saturated steps including
warmup. A missing vote was rejected. This establishes neither a physical
NCCL timing nor the frequency of those exclusions on a particular job.

## Rank agreement on the scorer

Equal graph, start, target and model dimensions permit different
functions on different ranks. Even an independently valid local
artifact binding can describe different weights. A global cutoff
requires the same scoring task on every rank.

The native permutation [runner](../../tools/production_runner.cu)
includes the resolved mode (uniform or model), plan versus execution
branches and ensemble presence in the initial vote. The ordinary
ensemble readout applies the intersection of supported and permitted
implementations. A rank can restrict it with an explicit pin. The
current ensemble interface promises a complete CUTLASS executor on
SM80 or later, including the aligned final head. A scalar head alone
uses a different specialization. If any rank requires the general
LibTorch readout, automatic peers take that same path. A conflicting
pin produces an error. One machine can expose different local ordinals.

For a real multi-rank execution, compare one [scorer identity](../../src/scorer_identity.hpp)
after all launchers load and before the first job. Do this once per
resident group. Setup probes can fail on a subset of ranks and must
reach their outer recovery vote without an inner scorer collective.
Uniform scores need no weight equality. A single rank makes no new
digest pass. No operation or state key is replaced by this identity.

- Native MLP uses the existing owned-tensor digest with the loaded
  graph. Native transformers bind the parsed manifest and every loaded
  tensor, including previously unbound legacy inputs.
- LibTorch MLP and transformer record shapes, roles, tensor bytes,
  transpositions and semantic settings. The blend verifies the table
  and tensors from the bytes used for parsing and conversion. For
  archives, feed the checked bytes directly to TorchScript. Reopening
  a verified filename can load different contents.
- Ensemble heads are ordered, with the bit pattern of each effective
  float coefficient, member identity, family, output arity, selected
  readout and inference grouping. A filesystem prefix or a decision
  to share identical loaded members does not define a new model.

The agreement relies on standard SHA-256 artifact identity. Byte-distinct
archives or native manifests may be rejected conservatively. Matching
inputs do not prove bit-identical floating-point reductions on different
devices. This check covers the native permutation path, independently
of the CNOT scorer protocol.

[The hosted test](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52495506042)
loaded one FP16 network in native C++ and CPU LibTorch in two
independent directories. Changing one finite bias byte and recomputing
valid local bindings was detected, as were a mode mismatch, a changed
coefficient and swapped members. The common-readout test used simulated
capabilities and contradictory pins. The CUDA rank and Torch launcher
compiled. The peer gather in this test was simulated. There was no NCCL
transport or heterogeneous physical GPU measurement.

### Scheduled search from the public API

An assigned scheduler process used to have two choices. The local
adapter rejected distributed invocations to avoid independent beams.
The external supervisor took an already constructed runner command.
CayleyPy can now join one scheduled job with
[`cluster_shared_dir`](../../integrations/cayleypy_native/CLUSTER.md#scheduled-cayleypy).
The native group owns K and the admission decision, including the
initial batch and available sort and staging lanes. No rank starts an
independent local tuning session or falls back to an isolated search.
Explicit full-frontier calibration remains local.

The scheduler supplies each placement. The inference planner receives
the whole cohort while the build targets the local architecture.
A request disagreement fails before compilation. A common source and
scorer are checked at distinct boundaries. Each worker has to show
the correct communicator coordinates and live width. The terminal may
come from a nonzero rank. Every rank independently checks a returned
solution against its graph. A no-solution result requires all workers.

[Installed test](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52497246168)
used three Python processes, Slurm variables for two placements (2+1),
the PyO3 decision and Rust subprocess supervision. It exercised K=17,
a second call with automatic width, and conflicting widths before build.
The test supplied synthetic GPU properties and replaced compilation and
the native worker with a controlled executable. This establishes the
dispatcher contract, not physical NCCL, capacity, or inter-node speed.

## Cost of an eligible natural full-step trial

The earlier six-step count above came from the unversioned timing receipt.
With natural growth v2 both selectors can observe dispersion after one
untimed saturated depth and two timed depths. Each timed observation is
the slowest participating rank at a common K. The two endpoints describe
only the observed range. They imply no confidence level, tail bound or
guarantee that a future step has a similar duration. The strict ordering
test and exact search remain unchanged. A longer explicitly requested
cohort still needs all its observations.

Bind the timing protocol and expected count before using a short
observation. Separate versions also apply to control forecasts and
routing decisions. A missing warmup or a partial comparison cannot
produce a verified winner. When compatible controls are available,
reuse them to price the decision before refreshing the control for a
live comparison. Charge the actual trial wall, including growth to K.
Reducing the saturated count from six to three does not halve the cost
of setup, compilation or reaching saturation.

[Installed control](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52501891325)
used the same two-process host fixture. The control, excluded loss and
complete gain used 3, 2 and 3 saturated steps. The 4-second cold sample
did not veto a gain. The old unversioned identity still rejects a
two-reading receipt. [Native selector](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52502403294)
checked matching receipts, the early exclusion path and the PyO3 protocol
boundary. These checks establish control flow, not GPU throughput.

## Check the executor's integer keys before comparing timing

The previous LibTorch MLP probe divided a full batch into groups of 32
parents. A difference above two score units relative to those other GEMM
shapes rejected the control. Smaller differences could still break a tie.
The new helper checks finite FP32 logits against their actual stored int32
keys on the measured full shape, its residual dispatch and each paired
capture. The independent host rounding implementation handles ties to even.
A second forward must reproduce every key at the original shape.

For a native MLP, compare the selected captured projection directly to the
uncaptured original on the same rows. Check the residual prefix with
poisoned output. The independent dense backbone has different arithmetic.
Report its key distance on the witness prefix once and split that work if
its dense workspace runs out of memory. For an ensemble, compare the
selected readout to its repeated invocation and check the numeric guard.
The LibTorch readout must match the same ordered FP32 computation. A
CUTLASS-to-FP32 difference is a separate measurement. The previous
two-unit cutoff is gone. Agreement of an executor with itself does not
establish equivalence of two independent arithmetic implementations.

Bind the actual executor and optional ensemble readout to scorer-keys-v1
in fresh, cached and recovery measurements. Changing batch still requires
the exact observed keys of both arms at every sampled rank and tail. A
stored promotion binds its ordered pair, count map, control and target
receipts and its repriced deployment on the submitted workload. These
are observations on the sampled inputs, not a guarantee about unseen
activations. The public search may keep an admitted control when it lacks
evidence for changing the scoring partition.

[Compilation and admission](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52504401996)
covered all three helpers and an independent rounding fixture. Two test
cases attempted to buy a 20 ms comparison on 12 ms of remaining work.
[The installed deployment check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52505402583)
now verifies that refusal before isolating the choice conditional on
funded evidence. [Rust](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52504703906)
tested pair import, fallback after capacity rejection and incomplete ranks.

## Rank-complete inference measurements

A full batch, a residual dispatch and a repeated forward are different
work. Warm the exact scorer and verify its keys before pricing it. The
new helpers time two full workloads per rank. This is the smallest
number with two endpoints for observed spread. It makes no confidence
or independence claim. A helper can request a longer series. Require
the declared length at each rank for all batches and timed tail shapes,
and take the slowest rank at each common index. A trailing unobserved
dispatch cannot be filled by timing the full shape.

The build binds the protocol and length. They travel through the
comparison, cache, startup fallback and the installed PyO3 boundary.
An older extension can defer to the Python rule. An untagged helper
still needs its legacy minimum, not a truncated new receipt. The
[installed and Rust checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52507897635)
exercise declared counts, incomplete cohorts and memory recovery.
[All three helpers compiled](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52506356152).
These checks alone do not establish that a real deployment saves time.

A cold scheduler rank can encounter an allocation failure inside a
scripted model. TorchScript can wrap the CUDA allocator exception in a
generic runtime error. A physical forward now compares the device OOM
counter immediately around each launch. A changed counter on failure
triggers the same collective capacity vote as a typed allocator
exception. Other exceptions still abort the request. The assumption
is one worker process controlling the allocator on that device during
startup, before the concurrent search and any benchmark work.
