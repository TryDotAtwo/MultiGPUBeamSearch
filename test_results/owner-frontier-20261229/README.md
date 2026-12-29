# Frontier storage and worker reuse

[Run 52453841653](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52453841653)
used two 12 GiB RTX 3060s on one node with native untrained Hamming
scores. Four observations completed. Job 4 finished search and replay
but failed in a separate test build. Each job had separate history,
logs and calibration. [Worker reuse](worker_reuse.jsonl) records the
session totals on the first row.

| Job | Work | Source delta | Preparation | Job including preparation |
| ---: | --- | ---: | ---: | ---: |
| 1 | Fixed K, original | initial | 255.255 s | 332.300 s |
| 2 | Fixed K, compact | 103,670 B | 263.483 s | 338.625 s |
| 3 | Public max | 0 B | 1.363 s | 110.777 s |
| 4 | Rotation replay, failed CMake call | 0 B | 1.615 s | 6.611 s |
| 5 | One parent per rank | 66,036 B | 253.323 s | 257.256 s |

The 4,779,571,470-byte dependency bundle crossed once. Setup took
563.751 s. Jobs 2 through 4 used the same verified binary. Job 5
arrived after job 4 and needed a native rebuild. Creation to confirmed
absence took 1,833.29 s and cost $0.065. [Retention](worker_retention.jsonl)
records three reviews of the same gap using the then-current controller,
including its prior re-estimation on review. These are historical
forecasts. A missing storage quote prevented pricing a stopped machine.
No restart or counterfactual saving was measured. See
[policy](../../docs/validation/owner-session.md).

## Fixed K on the same worker

[Original](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/f9a1417dad648058d02771898be0e51499d31993)
and [compact](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/c8618e418a1dd6392dda802cbba9196fcb2802d8)
used the reversed permutation in LRX on S120 with K = 37,481,794,
depth limit 31. Each rank used 14,336 parents per batch, 64 projection
rows per block, two rings, three shards, two sort slots and one
staging slot. This measures packed winners and histogram reuse together.

| Observation | Original | Compact |
| --- | ---: | ---: |
| Device-used peak on rank 0, bytes | 6,806,962,176 | 6,137,970,688 |
| Device-used peak on rank 1, bytes | 6,805,651,456 | 6,136,659,968 |
| Native search, slower rank | 58.946 s | 58.389 s |
| Launch including process and disk history | 61.074 s | 60.052 s |
| Slower rank per full layer, indices 28 through 30 | 10.233 / 8.766 / 17.944 s | 9.505 / 8.845 / 17.921 s |
| Total candidate bytes sent by both ranks | 8,128,233,920 | 8,127,816,704 |
| Total final payload bytes sent by both ranks | 14,849,883,800 | 14,849,883,800 |

NVML sampled every 20 ms over the launch, including other device use.
Idle bytes matched per rank. The decrease was **668,991,488 bytes
(638 MiB) per device**. One pair with varying layer times does not
establish acceleration. Launch excludes build and offline digest
checks. Total job time including preparation was slightly longer.
The wire used four bytes per link in both versions. The original
donor used a 32-byte CandidateMeta without logging its stride (null).
The compact donor reported four bytes.
[Per-rank measurements](frontier_storage.jsonl) include control traffic.
Candidate totals differed by 417,216 bytes, hence the false all-traffic
equality flag. Both control totals agreed.

Each run produced 215,000,638 decoded parent links, including 99,976,975
cross-rank links. The [checker](../../tools/benchmark_final_storage.py)
validated parent bounds against prior counts, move and rank ranges,
padding and width. For every rank and depth the [counts and SHA-256
digests](frontier_ancestry.jsonl) of ordered records agreed. From the
same root, equal parent rank, index and move imply equal states at
every position by induction. This tests equivalence under existing key
semantics. Identity of the large action remains unproven.

## Public max

The [ordinary call](auto_full_layers.jsonl) admitted **K = 90,594,610**
and rejected K + 1 for the tested plan after 27 arithmetic checks.
It kept the preferred two rings, one sort slot and one staging slot,
with four shards. Each rank expanded 45,297,305 parents at depth index
30. That layer took 22.169 s. Peak device use reached 12,884,508,672
bytes on rank 0. The 109.064 s call includes 12.286 s calibration
with 2.148 s for width planning. Preparation was separate.
No solution was found by this depth. Identity was `hash128_unproven`.
A global maximum is unproven.

The [earlier series](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/2bf29453f86497805d9c1337df9987f23707566a/test_results/owner-reuse-20261229/README.md)
reached 74,963,588 with different geometry in another activation.
The difference in observed widths is 20.85%. Only the fixed-width
comparison controls for geometry on the same host.

## Paths and the incomplete observation

On the period-eight action the native runner certified identity and
[replayed](rotation_replay.jsonl) three length-three paths per call at
one GPU max, two GPU max and two GPU fixed K = 8. Both max calls selected
K = 4. [Placement](frontier_placement.jsonl) includes the two-rank
single-frontier and two-frontier paths. Job 4 then passed the copied
runner's bin directory to CMake. Neither `static_memory_cuda_tests` nor
`union_memory_cuda_tests` ran. The [corrected launcher test](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52459291534)
uses two C witnesses on hosted CPU to check real CMake and process paths
among multiple cached builds. It supplies no CUDA unit-test result.

The [last revision](https://github.com/TryDotAtwo/MultiGPUBeamSearch/commit/b221015470e368e92790eebdbb0b4a2fec2e1924)
preserves the space for solution exchange and path reconstruction at
K = 2 on two devices. Global parent counts were 1, 2, 2. Each rank
supplied one solution and both replayed. Larger communicators have
arithmetic coverage only. No trained model or inter-node transfer was
measured in this series.
