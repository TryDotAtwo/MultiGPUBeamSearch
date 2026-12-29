# Ordered parent retirement on a single state array

[Six tasks on one host](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52476472953)
used two RTX 3060 GPUs, CUDA 12.8 and untrained Hamming scores.
The [first revision](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/a23b6234e0aa32accad3c96876d9d8c901d98894)
and the [direct packet revision](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/49d5dfc2519ef5b507a0688c3f5b34af418947f5)
share the [same logical contract](../../docs/validation/ordinal-frontier.md).
No physical inter-node traffic or trained model was measured.

## Matched width

On the reversed permutation of 120 symbols with three moves, set K to
37,481,794 for 31 expansions. Every run used 14,336 parents per batch,
two rings, one staging slot, three logical shards, two active sort slots,
64 projection rows, four-byte history and ordinal placement.

| Storage | Launch s | Full layers 28, 29, 30 in s | Median finalize ms | Median D2H ms | Peak MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| Double | 58.870 | 9.152, 8.208, 17.970 | 3920.58 | 89.95 | 5853.625 |
| Single | 57.561 | 8.888, 9.259, 17.233 | 2932.66 | 89.92 | 5997.625 |
| Single, direct packets | 56.460 | 8.720, 8.046, 17.147 | 3021.94 | 89.94 | 5997.625 |

[Each layer](ordinal_full_layers.jsonl) uses the slower rank for each
metric separately. Finalization and the copy can overlap. The launch
clock includes startup and all depths, excluding the independent
fingerprint pass and earlier executable preparation. [NVML](ordinal_storage.jsonl)
sampled every 20 ms. The larger of the two device peaks is shown.
The double buffer already reused retired banks. At this width one arena
cost 144 MiB more on each GPU, consistent with the two persistent uint32
vectors for 18,740,897 local parents. The single layout remains a
capacity and parallelism recovery option. Three full layers in one pass
do not establish a timing distribution.

The first revision [compared the two layouts](../../tools/benchmark_ordinal.py).
The second used the selected words and reused response storage for requests.
All 62 ordered rank/depth pairs have [matching lengths and SHA-256 digests](frontier_ancestry.jsonl)
across the three records. The 215,000,638 decoded links include 99,976,975
cross-rank parents. The [decoder](../../tools/benchmark_final_storage.py)
checked each parent, route, move and the next layer's observed parent counts.
The same root, moves and ordered links determine the same logical states by
induction. Digest matches cannot establish injectivity of the search's
128-bit state key over the reachable group.

| All depths, both senders | Candidate bytes | Final payload bytes | Final control bytes |
| --- | ---: | ---: | ---: |
| Double | 8,127,816,704 | 14,849,883,800 | 49,120 |
| Single | 8,125,725,440 | 13,808,914,676 | 14,128 |
| Single, direct packets | 8,128,233,920 | 13,808,914,676 | 7,008 |

These are application counters. Candidate bytes vary with threshold timing.
The direct layout fitted 6,400,319 items per packet. Credit rounds fell
from 470 to 194, and tail rounds from 113 to 31. Payload traffic was
identical in the two single-arena runs.

## Ordinary public max

Both calls chose K = 111,466,308, two physical rings, one resident
staging slot, one active sort lane, 19 shards and single-arena ordinal
placement on both GPUs. Concurrency matched the native pre-pressure
targets. Each rank expanded 55,733,154 parents at depth 30. The largest
sampled device usage was 12,884,508,672 bytes in both calls.

| Revision | Sizing s | Calibration s incl. sizing | Call s incl. calibration | Only full layer s |
| --- | ---: | ---: | ---: | ---: |
| First | 16.647 | 27.780 | 122.656 | 26.8257 |
| Direct packets | 16.974 | 25.655 | 121.945 | 27.1005 |

The [live full layer](auto_full_layers.jsonl) sent 4,989,943,392 candidate
bytes and 8,005,523,792 final payload bytes in both calls. The second
call used 134 credit rounds versus 260. No full-layer speedup is visible.
The earlier [90,594,610 result](../owner-frontier-20261229/README.md)
had a different activation and geometry. The difference of 23.0% in
observed width cannot be attributed to storage alone.

[Each sizing trace](ordinal_sizing.jsonl) includes the same failed
confirmation at 111,585,524, 55 checks including that refusal and 24
startup observations. The confirmed width's successor was rejected.
Discrete layout changes elsewhere remain possible. Neither call proved
a global maximum. Neither found a solution. The state-identity certificate
was `hash128_unproven` on this large action.

## Physical correctness and host costs

* The [cycle fixture](ordinal_cycle.jsonl) exercised two saturated layers
  with four- and eight-byte links, including a parked response. The staged
  history check and the other [rotation calls](rotation_replay.jsonl) replayed
  three solutions each on one or two GPUs. The small action had an affine
  identity certificate. The [two CUDA arena tests](arena_checks.jsonl) passed.
* [Six observations](worker_reuse.jsonl) used one 4,779,571,470-byte
  CUDA bundle. Provisioning took 614.992 s. Executable preparation took
  266.661 s and 279.111 s for distinct native inputs. The source delta
  was 103,077 bytes and took 4.543 s. The other four preparations took
  1.026 to 1.668 s. The series clock through verified teardown was 2032.33 s
  or 1.1291 GPU-hours. The observed bill was $0.084 for the whole series.
  Repeated session fields are not additive.
* [Three successive decisions](ordinal_decisions.jsonl) retained the host
  through the initial 259.65 s forecast. With no further request the next
  supported wait was 935.39 s. Its predicted net savings were negative
  by $0.0202. [Alternatives](worker_retention.jsonl) use earlier compatible
  observations at each review. A missing stopped-disk quote prevented a
  priced suspension comparison.
