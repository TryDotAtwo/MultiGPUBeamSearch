# Stable owner partition and bounded exchange

The original tiled routing and bounded staging switches apply to the permutation
runner. They preserve the selection policy and the 32-byte CandidateMeta
representation. An independent opt-in wire format can send 24 bytes per candidate. Owner routing alone cannot reduce
the expected remote fraction of 1 − 1/W for uniformly distributed hashes.

[Public dataset](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBeamSearch-results) · [Verified table snapshot](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBeamSearch-results/tree/c2c6c205b6dd373f78911efe12e2bb6e148ada0f/measurements/owner-exchange-20261226) · [Publication and anonymous byte comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51983281598)

## How to use it

```python
from multigpubeamsearch import NativeOptions

options = NativeOptions(num_gpus=2, stream3_owner_tiled=True, stream5_shared_slot=True)
```

Direct launches use `BEAM_STREAM3_OWNER_TILED=1` and
`BEAM_STREAM5_SHARED_SLOT=1` on all ranks. Both direct flags default to off.
In the Python adapter, omitting the options permits admission fallback and
measured selection at fixed width during full-frontier calibration. Explicit
booleans pin each choice. For a supported autotuned model, `beam_width="max"`
chooses the shared slot without extra owner-scan scratch by default. This keeps
the memory policy identical across discovery, working-width comparison and
search. Explicit switches still override both defaults. Fixed-width GPU
measurements below use the explicit controls.
For more than two ranks the count matrix and bounded waves are always used,
including with the original per-ring allocation. Two ranks keep the old
transport when the shared slot is disabled. Rebuild the runner to use the new
options. Even on one node, ranks now agree on
free memory and protocol geometry before entering the collective loop.

## Ordering and storage

* For two ranks each 256-thread block scans the remote bit. The remote prefix
  plus the local index within the remote subsequence gives a stable wire index.
  Subtracting the remote prefix from the input index gives a stable local index.
* For more ranks one warp counts each distinct owner represented in its lanes.
  The per-owner scan runs over tiles in increasing source order. The lane
  position within its warp and the populations of earlier warps give the exact
  position within the tile. The local interval is removed from the wire buffer.
  The payload still points at the original candidate, including the ring slot.
* The tiled route borrows the partition keys and owner scratch before collection.
  The shared send slot survives until the last payload transfer completes.
  The local pending array can receive the next payload only after local
  collection finishes. An explicitly larger receive window is allocated separately.
* If B is the batch capacity and R the ring count, the old default allocates
  32 × R × (B + 2B) bytes for send and receive records per rank. The shared
  default needs 32 × B additional bytes for sends, with receive reusing the
  existing pending array. The count matrix costs 4 × W² bytes per rank.
  Shard admission still reserves both local and incoming work.
* Each receiver concatenates source intervals in increasing rank order. Wave j
  intersects each interval with [jC, (j+1)C), for its own capacity C. Disjoint
  intersections cover each input record exactly once. Ranks with no incoming
  records follow the same wave and pressure protocol. No shard-local truncation
  or change to the hash identity contract is introduced.

## Evidence on RTX 3060

[Partition replay](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51940653963)
used two GPUs independently. Each case ran both graphs on the same device.
All 38 outputs passed the CPU oracle including counts, offsets and ordered
metadata. The times below cover owner routing only, averaged over seven CUDA
graph replays. W counts logical destinations. These timings exclude NCCL.

| W | Uniform, old → tiled (ms) | Skew, old → tiled (ms) |
|---:|---:|---:|
| 2 | 11.040 → 0.264 | 11.664 → 0.266 |
| 4 | 10.504 → 0.262 | 11.299 → 0.264 |
| 8 | 10.520 → 0.264 | 11.183 → 0.264 |
| 32 | 10.267 → 0.297 | 11.235 → 0.268 |
| 128 | 13.720 → 0.346 | 13.362 → 0.283 |

Uniform used 1,048,576 records. Skew used 1,048,559 records and forced 15
of every 16 to one peer. A nearly empty 1,048,576-capacity batch can regress.
At W=2 an empty prefix took 10.68 → 17.08 μs. The scans still cover the
allocated tile count. This is one reason to expose independent controls.

[Hosted validation](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51940501178)
covered the exchange plan including skew and overflow through W=128.
[Adapter tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51945003492)
passed 123 checks.
[Public session tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51945003504)
passed 90 with 4 skips. Physical multi-node behavior and sustained receive
pressure with more than two GPUs remain unmeasured.

## Paired full searches on two RTX 3060 GPUs

The memory benefit is consistent. The change in median layer time is small and
has opposite signs in the two workloads. Each row compares two modes of the
same binary on a single two-GPU host. The modes are the original owner split
and per-ring staging, then the tiled split and a single shared slot. Both
include the same count-publication and scatter synchronization fixes.

| Workload and run | Parents | Median layer (s), old → new | Change | Peak on busiest GPU (MiB), old → new | Saved per GPU |
|---|---:|---:|---:|---:|---:|
| [Cube555 ensemble](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51946375207) | 262,144 | 19.0388 → 18.8408 | −1.04% | 3267.125 → 2953.125 | 314 MiB |
| [Cube555 Hamming](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51946387949) | 2,097,152 | 3.27940 → 3.34387 | +1.97% | 1535.125 → 1397.125 | 138 MiB |

Input 1020 uses the same 30 moves in both workloads. The learned ensemble
mixes the transformer and residual MLP at 0.8 and 0.2. Hamming uses a fixed
native scorer. Compare within rows because host, scorer and beam differ
between rows. Both modes kept the requested width, parent batch, shard count,
ring geometry and Stream 4 scheduling. The receiving capacity and shard
headroom changed together. Even with only one ring the ensemble saved memory
through the smaller reserve and reuse. Hamming reduced 33 send slots to one.

The release run timed the slowest rank per depth after excluding the first
saturated layer. The three matched layers were 5–7 for the ensemble and 6–8
for Hamming. NVML sampled each GPU every 20 ms over the search. The corresponding
static allocations fell by 315.04 and 137.57 MiB per rank. The ten-depth
wall times were 119.48 → 118.20 s and 19.18 → 18.97 s. These are single paired
runs in a fixed order. They do not establish a general speedup or the separate
effects of the two switches.

### Correctness and traffic

The trace build used width 131,072. All eight ordered frontiers matched
byte-for-byte by rank with zero padding in both workloads. A separate
width-8192 case recovered the same move indices [21, 11, 1] in all four
searches. Independent application of those moves reached the center.
The bounded ten-layer performance cases did not solve input 1020.

| Trace | Candidate bytes sent, both ranks, old → new | Stream 3 (ms), old → new | Stream 5 (ms), old → new |
|---|---:|---:|---:|
| Ensemble | 96,433,408 → 96,433,408 | 14.69 → 7.20 | 38.81 → 36.94 |
| Hamming | 66,065,920 → 66,065,920 | 76.36 → 59.23 | 122.35 → 125.54 |

Candidate bytes are summed across all eight depths, counting each send once.
They exclude control messages and finalization. Per-rank sends matched the
other rank's receives. Stream times average the per-layer maximum across
ranks over the final four depths. Streams overlap, so these values are not
additive. The release timing and the trace have different widths.

[Measurements and per-rank digests](../../test_results/owner-exchange-20261226/)
include the three per-layer samples, each host's memory and the exact input
revisions. [Provider reconciliation](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51950077447)
found no active instances and USD 0.367 in charges across eight leases,
including five provisioning or build failures. The split was USD 0.238 GPU,
0.039 disk and 0.090 inbound traffic. This is the provider snapshot for the
initial campaign.

## Maximum natural layer on two RTX 3060s

The planner evaluated 1 through 128 shards per rank with two staging slots
and one sort slot. Both layouts selected two shards. Each pair used the
same GPU host, fixed Hamming predictor, two ranks, parent batch, ordinary
owner grouping and a 16-entry CUDA graph pool. The search grew from the
specified input. The reported depth is zero-based. A valid full layer
requires both the summed parent and summed output counts to equal K.
The maximum is conditional on the planner budget, batch, alignment and
geometry search. It does not establish a hardware limit for other models.

| Input | K in both layouts | Parents per batch | Depth | Seconds, private / shared | Peak MiB per GPU, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Cube555 1020](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51951527936) | 46,043,136 | 273 | 6 | 84.7093 / 84.3080 | 11,559.125 |
| [LRX reversed S120](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51951530067) | 53,145,600 | 2,730 | 29 | 12.9175 / 12.6200 | 11,560.4375 |

These are single saturation observations. They establish working capacity.
One layer per arm is insufficient to rank throughput. Device memory was
sampled every 20 ms over the entire native search. The [phase report](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51954565796)
shows why shrinking Stream 5 alone left the peak unchanged. The stream
arena must accommodate final materialization, with survivors still live.
The two layouts have the same scratch size and current frontier allocation.

| Per GPU, bytes | Current frontier | Final materialization | Scratch including live survivors | Total static |
| --- | ---: | ---: | ---: | ---: |
| Cube555 | 3,683,450,880 | 5,940,589,568 | 7,797,159,168 | 11,480,651,264 |
| LRX | 3,401,318,400 | 5,993,085,440 | 8,133,688,064 | 11,535,047,680 |

### Graph pool and reproduction

Both initial launches passed static admission and then failed in
`cudaGraphInstantiate`. The previous native heuristic default scaled the
physical pool with the local logical shard, to 1,406 and 1,623 entries.
Executable allocations occur outside the static arena. The
[control update](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51953512993)
set `BEAM_RING_COUNT_LIMIT=16` in the capacity harness before rerunning
both planners and both searches on the same instances. The successful
runs include this change on top of the source SHA in
[capacity.jsonl](../../test_results/owner-exchange-20261226/capacity.jsonl).

The ordinary automatic planner now reuses the existing eager limit for
every backend. This bounds concurrent allocations. The dispatcher recycles
rings until every parent has been processed. Set `BEAM_RING_COUNT_LIMIT`
to a positive uint32 to override the default, including to reproduce a
larger historical pool. Manual `BEAM_RING_COUNT` still takes precedence
in manual mode. Sixteen is an observed working bound, with no claim of
throughput optimality or guaranteed graph admission on other devices.

## Transport and frontier experiments on the integrated runner

The [integrated CUDA changes](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/c190a228e1ca0cb6b4d40302b0d85deaba0db761)
preserve the bounded exchange code. The public permutation adapter accepts
the following independent controls.

```python
from multigpubeamsearch import NativeOptions

options = NativeOptions(num_gpus=2, stream5_shared_slot=True,
                        stream5_compact_wire=True, single_frontier=True)
```

Multi-rank single-frontier storage requires final placement by parent source,
which this option enables. Set `final_birth_placement=True` for an otherwise
identical two-buffer control. Placement can change the physical indices that
break ties on later depths. Keep it fixed when measuring storage. The default
placement remains available. CUDA-specific controls stay outside the strict
Rust descriptor and are included in the native session identity.

### Compact transport at fixed placement

The [release comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51957235658)
used Cube555 input 1020 with native Hamming, ordinal placement, tiled routing
and one shared staging slot. Both formats preserve the 128-bit hash and
32-bit local parent index. The compact record carries the 24-bit score and
8-bit move in one word. Ordered receive intervals supply the source rank.
The in-memory candidate ABI remains 32 bytes.

| K = 2,097,152, depths 6–8 | 32 bytes | 24 bytes |
| --- | ---: | ---: |
| Peer candidates | 20,453,954 | 20,453,954 |
| Candidate bytes sent | 654,526,528 | 490,894,896 |
| Final payload sent | 687,786,528 | 687,786,528 |
| Counts, both stages | 24,432 | 24,432 |
| Total peer bytes sent | 1,342,337,488 | 1,178,705,856 |
| Median slowest-rank layer, s | 3.34468 | 3.35682 |
| Sampled peak per GPU, MiB | 1,359.125 | 1,359.125 |

These are logical non-self transmissions summed over both ranks. A receive is
not counted again. Collective traffic, protocol headers and PCIe transactions
are outside this accounting. Compact candidates reduced measured candidate
bytes by 25% and all counted bytes by 12.19%. The timing difference was +0.36%.
The three depths supply a descriptive comparison, with no evidence of faster
end-to-end execution. Depth 5 was the first full warmup. Depth 9 was outside
the common timed window. It had 6,819,848 vs 6,808,846 sends despite identical
final payload byte counts. Counts alone cannot establish frontier identity.

A [separate ordered trace](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51959574792)
at the same K compared both ranks through all ten depths. Every state byte,
rank order and padding matched, including the two 1,048,576-state outputs at
depth 9. The event count differences are already present at the Stream 3
threshold filter, upstream of the wire encoder. At depth 9 the compact
arm passed 21,722 more candidates, retained 21,722 more local uniques and
sent 11,002 more candidate records. This reverses the sign seen in the
release run. Changes in when a tighter threshold becomes visible are
consistent with those observations. The trace cannot locate a specific
threshold publication or prove identity in the uninstrumented binary.

### Reusing parent slots

The [Cube555 comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51956957545)
uses native Hamming, birth placement and compact transport for both arms.
After selection the runner groups references by parent chunk, snapshots live
parents for that chunk, recycles slots and publishes a new logical map.
The comparison at K = 131,072 checked ordered states and zero padding
on both ranks across eight depths. An independent replay at K = 8,192
reached the goal with the same moves `[21, 11, 1]`.

| K = 16,777,216, depths 7–9 after warmup | Two frontiers | One frontier |
| --- | ---: | ---: |
| Median slowest-rank layer, s | 25.9807 | 26.0785 |
| Sampled peak per GPU, MiB | 4,815.125 | 4,411.125 |

The peak dropped by 404 MiB on **each** device, with a +0.38% difference in
the median. The next table changes width. Each entry reached a complete
input and output layer on both ranks, using the earlier disjoint A/B layout.

| Graph | Two frontiers | One frontier | Width increase | Layer times at those widths, s |
| --- | ---: | ---: | ---: | ---: |
| Cube555, 30 moves, depth 6 | 45,993,984 | 64,696,320 | 40.66% | 84.4765 / 119.419 |
| [LRX on S120](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51957101789), 3 moves, depth 29 | 52,838,400 | 71,208,960 | 34.77% | 11.1863 / 13.0493 |

The capacity runs used the same parent batch within each graph and searched
for the shard geometry independently. They disabled tiled grouping and kept
the shared slot. The recorded widths are working maxima in that planner's
search space, with its native free-memory reserve. They do not predict the
capacity of a resident neural model. The peak sensor polled both devices
every 20 ms. It can miss short-lived allocations.

### Sharing storage with retired survivor banks

The native default lets phase 3 overwrite retired A/B records.
`BEAM_REUSE_RETIRED_SURVIVORS=0` selects a disjoint native control.
Let E be expansion scratch excluding survivor banks, U the union scratch,
S the exact-selection extent, M the materialization extent and A the bytes
of records safe to overlap. After alignment, the first bank begins at
max(E, U, S, M − A). The alias is bounded by the actual record array.
The selection stream completes its final read before materialization
writes. The reset still owns counts, thresholds and histograms after
the banks. Pre-selection gather and reconstruction keep their own prefix.
For a single frontier only the two temporary uint32 arrays per slot are
credited. See the [native planner](../../cuda/static_memory.cu) and
[measurement procedure](../../tools/benchmark_survivor_reuse.py).

Each test planned all four combinations at the same GPU budget of
11,470,241,792 bytes per rank. The disjoint widths matched the earlier
physical tests. The two new ceilings per graph were grown and measured
in this comparison. Each output rank owned exactly K/2 full states.

| Graph and storage | Disjoint K | Reused K | Added width | Bytes shared per rank at new K | Full layer at new K, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Cube555](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51960647718), two frontiers | 45,993,984 | 54,816,768 | 19.18% | 2,192,769,024 | 101.726 |
| Cube555, one frontier | 64,696,320 | 66,191,360 | 2.31% | 264,765,440 | 121.900 |
| [LRX](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51961312513), two frontiers | 52,838,400 | 64,819,200 | 22.67% | 2,592,866,304 | 12.1913 |
| LRX, one frontier | 71,208,960 | 73,031,680 | 2.56% | 292,126,720 | 13.5796 |

Together, one frontier and the safe A/B overlap raised the working ceiling
by **43.91% on Cube555** and **38.22% on LRX** over disjoint two-buffer
storage. The effects do not add. Once a full state slab disappears, the
room for additional reuse is much smaller. At each maximum the peak was
11.27 GiB per GPU to two decimals, including the existing device footprint.

For correctness, the separate Cube555 trace at K = 2,097,152 compared all
ordered state bytes and padding at ten depths for each layout against
its own disjoint control. Actual overlap was 84,768,992 and 8,388,608
bytes per rank, respectively. Both ordered comparisons passed. At maximum
width and on LRX the checks cover capacity and complete rank populations.
The equal-width traces are diagnostic builds, so the new alias has no
matched release timing claim here.

[Admission and measured layer table](../../test_results/owner-exchange-20261226/retired.jsonl) ·
[Cube555 comparison](../../test_results/owner-exchange-20261226/retired-cube-report.json) ·
[LRX comparison](../../test_results/owner-exchange-20261226/retired-lrx-report.json)

### Scope and cost

The [Vast account reconciliation](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51963146271)
found no active campaign leases and no pending charges for the twenty
instances. Total attributed spend was USD 0.947, including USD 0.607 for
compute, USD 0.093 for storage and USD 0.247 for transfers. All measured
dual-rank runs used two physical RTX 3060s on one host. The CPU coverage
of larger logical rank counts does not establish multi-node performance.
