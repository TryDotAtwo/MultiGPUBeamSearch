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
`BEAM_STREAM5_SHARED_SLOT=1` on all ranks. Both default to off.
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
[Adapter tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51941747564)
passed 117 checks.
[Public session tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51941747619)
passed 90 with 4 skips. Physical multi-node behavior and sustained receive
pressure with more than two GPUs remain unmeasured.
