# Paged goal capture on a shared release

[One GitHub Actions run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52462440652)
used a single host with two RTX 3060 devices, CUDA 12.8 and the built-in
Hamming scorer. All four observations succeeded. The input uses a cycle of
length eight at the 120-position ABI. Starting at rotation +1, moves add
1, 3 or 5. Move IDs 0, 1 and 2 correspond to those three shifts. The
complete set of three-move words returning to zero has seven elements.
Direct search first deduplicates the two-move prefixes and keeps three
finishing moves at K = 4. A backwards radius of one discovers all seven
paths when processing those prefixes.

## One dependency transfer and one runner build

[The worker table](worker_reuse.jsonl) records the source, actual build
key and binary digest for each observation. The initial CUDA bundle was
4,779,571,470 bytes. Provisioning and installation including transfers took
600.145 s. From allocation through confirmed release the elapsed time was
997.86 s, or 0.5544 GPU hours. Observed spend for this series was $0.050.

| Observation | New source bytes after setup | Runner preparation, s | Experiment including preparation, s |
| --- | ---: | ---: | ---: |
| Eight native searches | Initial checkout | 291.365 | 301.131 |
| CUDA memory tests | 0 | 1.190 | 9.460 |
| Narrow distributed collection | 0 | 1.212 | 4.193 |
| Public CayleyPy call on a new revision | 44,588 | 1.270 | 7.014 |

Experiment times exclude activation, control-plane connection and transfer.
The source delta took 4.220 s. The last three observations used the same
release binary. Auxiliary CUDA tests built their own targets. Work was
queued before the first observation finished. The run supplies no timing
for a speculative idle hold, a stopped host or a failed restart.

## Recovery and path order

[Native results](solution_capture.jsonl) compare a complete list with a
one-slot list on the same runner in each row. [Every collected path](solution_paths.jsonl)
includes position in the output, rank, prefix, suffix and original move IDs.
First mode emits a single path. All eight checks returned the same first
path [1, 0, 1] and preserved the configured width. The two capacities
matched the full ordered records, including owner and suffix, within each
collection comparison. The controls did not use recovery.

| GPUs | Mode | Radius | Hits by rank | Recovery pages with one slot | Paths replayed per call |
| ---: | --- | ---: | --- | --- | ---: |
| 1 | collect | 1 | 7 | 3 | 7 |
| 1 | first | 1 | 7 | 1 | 1 |
| 2 | collect | 0 | 2 + 1 | 1 + 0 | 3 |
| 2 | first | 0 | 2 + 1 | 1 + 0 | 1 |

The [ordinary public call](public_collection.jsonl) with two GPUs kept
K = 4, auto calibration and a radius of one. Three slots per rank came
from the move count. Rank 0 recovered five hits. Rank 1 delivered two
directly. All seven paths matched the independently enumerated words and
replayed. The runner certified affine identity on this small orbit. The
call took 5.364 s including 3.929 s of calibration. Native search alone
took 0.03394 s. NVML sampled every 20 ms and reached 636,616,704 used
bytes on each GPU, including the idle allocation.

Both [CUDA tests](arena_checks.jsonl) ran from the registered build
tree, closing the auxiliary launch failure in the
[earlier activation](../owner-frontier-20261229/README.md). A simulated
128-rank memory plan is a layout test only.

## Smallest nonempty two-rank frontier

At [K = 2](rotation_replay.jsonl) the global parent counts were 1, 2, 2.
Each rank supplied one solution, and both paths replayed. The gather
sends up to the actual maximum local list length. With one record on each
rank this requires one record per rank, even when the caller asks for all
solutions. The previous implementation padded to the selection page limit
of 65,536 records in this case.

| Activation | Native search, s | Complete launch, s |
| --- | ---: | ---: |
| [Earlier](../owner-frontier-20261229/rotation_replay.jsonl) | 1.65608 | 2.80500 |
| This series | 0.01438 | 1.60663 |

The two activations used the same GPU class and different builds. This narrow case exposes redundant collectives. It gives
no isolated speedup estimate for large beams, trained scorers or physical
multi-node operation.
