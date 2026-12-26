# Stable owner partition and bounded exchange

The two switches apply to the permutation runner. The existing selection policy
is unchanged. The producer still sends the same 32-byte CandidateMeta for
every nonlocal winner of local deduplication. Owner routing alone cannot reduce
the expected remote fraction of 1 − 1/W for uniformly distributed hashes.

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
