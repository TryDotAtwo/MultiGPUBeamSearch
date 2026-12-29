# Worker reuse, width and input projection

[Run 52447589999](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52447589999)
used two 12 GiB RTX 3060s on one physical machine. Scores are from an
untrained native Hamming model. No other node, model or GPU is implied.

## One activation

The initial 4,779,571,470-byte CUDA archive was transferred once. Worker
setup took 540.240 s. Creation to confirmed release took 1,285.07 s and
the observed bill was $0.060. Each observation had fresh inputs for its
graph, logs, calibration history and result storage. The dependencies and
the native build cache were shared. The first row of `worker_reuse.jsonl`
carries the session totals. Missing delta on the initial row means a
complete source upload.

| Code in this observation | Source delta | Preparation | Experiment including preparation |
| --- | ---: | ---: | ---: |
| Public max | initial | 283.357 s | 381.995 s |
| Additional Python diagnostics | 53,517 B | 1.175 s | 13.337 s |
| Changed C++ and CUDA | 28,050 B | 259.294 s | 274.582 s |

The first two build keys and binary hashes match. No second CMake step
ran for the Python revision. Changing native inputs required another
build. Neither repeat needed the CUDA archive. This series had pending
work. It exercises neither the uncertain-arrival waiting policy nor
a restart after suspension. The [controller notes](../../docs/validation/owner-session.md)
distinguish those cases.

## Width from the public search

On reversed LRX over 120 positions the public call with depth limit 31
selected K = 74,963,588. It completed 31 layers without a solution. The
27 width checks took 2.856 s within 10.726 s of calibration within a
98.295 s call. The arithmetic planner rejected K + 1. These are local
admission results under the observed free memory and layout. A global
maximum over all layouts is unproved. Both ranks used 14,336 parents per
batch, two rings, one staging submission and one sort lane, meeting their
pre-budget targets. Sampled peak across the ranks reached 12,884,508,672 B.
NVML was sampled every 20 ms during search and preparation is excluded.

| Zero-based full depth | Parents per rank | Slower rank | Candidate payload sent | Final payload sent |
| ---: | ---: | ---: | ---: | ---: |
| 29 | 37,481,794 | 21.6245 s | 3,398,739,808 B | 5,896,414,844 B |
| 30 | 37,481,794 | 20.2051 s | 3,272,862,272 B | 4,263,049,800 B |

The per-rank rows of `auto_full_layers.jsonl` repeat the call-wide times
and report sent bytes separately, including count traffic. The table
sums nonlocal payload counters over ranks. This ordinary call retained
ordinal placement and two frontier buffers. The reported state identity
was `hash128_unproven`. Deduplication by the full Hash128 key does not
establish injectivity on this graph.

## Matched Stream5 pressure

For K = 16,384, the private one-ring layout requires 543,809,234 device
bytes per rank. Set this as a synthetic planner budget on both devices
and exercise actual allocation and graph upload. The automatic layout
used 543,790,802 bytes, restoring two rings with one shared exchange slot.
Both choices retained B = 256, two staging submissions, eight shards and
eight sort lanes. Launch the resulting schedules without the synthetic
reserve to compare ordered history through the first complete layer.
All 53,595 entries matched, including 27,592 remote parents. One full
layer took 47.28 and 45.57 ms respectively. This is a capacity and
correctness observation. It does not estimate a stable speed difference.
The synthetic budget excludes the context and setup cost. See
`slot_admission.jsonl` for the separate measurements.

## Native projection

The [direct cluster benchmark](../../tools/benchmark_projection_cluster.py)
requested K = 2,097,152 with 28 steps. Both launches independently selected
14,336 parents per batch. The second selected 64 rows per block, using
12 resident blocks per SM on each of the 28-SM devices. The model
forecast two waves and 2,688 active arithmetic warps for a full packet.

| Arm in order | Rank-launch wall | Median of all five full layers | Peak sampled device use |
| --- | ---: | ---: | ---: |
| Explicit one-row control | 7.408 s | 0.85524 s | 1,211,760,640 B |
| Automatic projection | 6.207 s | 0.71985 s | 1,211,760,640 B |

Both launches used the same executable, admission scope and downstream
layout, and reached the depth limit. The rank-launch wall includes
admission and termination, excluding the common preparation. The automatic
arm took 16.2% less time in this ordered pair. It had the same traffic
totals and all 16,486,973 parent/move/owner records matched byte for byte.
Of these records 7,581,980 referenced a parent on the other rank. Matching
lineage from the same root determines the ordered states by induction.
No raw GPU state dump was collected. The comparison cannot separate
run order effects and does not extrapolate to other models.

Each row of `direct_projection.jsonl` records one rank and repeats the
synchronized layer times and complete launch wall. A missing occupancy
observation for the control means it was explicitly selected.

## Replay on a different graph

`rotation_replay.jsonl` uses offsets 1, 3 and 5 modulo 8, starting at +1.
The global parent counts are 1, 3 and 4. One and two ranks selected
K = 4 automatically. Two ranks preserved numeric K = 8. Each invocation
replayed all three solutions of length three. Both ranks supplied
solutions on each two-rank invocation. Each participating rank certified
`affine_injective` for the root and active table.
