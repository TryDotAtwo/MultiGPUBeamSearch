# MultiGPUBeamSearch owner exchange measurements

Source and experimental scope are described in the [validation note](../../docs/validation/stable-owner-exchange.md).
The [RTX 3060 trial](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51940653963)
used the [SM86 binary](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51940136065)
built from 050e7662cb378138757eb9bf840f1344ee9e053f. The binary artifact was
created before a separate runner compile probe failed due to an omitted compiler
definition. The [corrected compile check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51940501178)
passed. The partition table contains individual CUDA graph comparisons. The layer
table contains one row per measured full layer and mode. Trial-wide memory
and wall-time fields repeat on each layer. Use the two JSON reports for
frontier digests, path checks and traffic at the traced width. See the
[validation note](../../docs/validation/stable-owner-exchange.md) for
definitions, timing boundaries and the full comparison. No third-party
models, input states, machine identifiers or private access details are included.

The capacity table records the maximum width that produced a full natural
layer under the native Hamming planner on two RTX 3060s. Each row carries
per-rank populations, elapsed wall time, sampled memory peaks and the static
allocation layout. The workflow revision plus the listed control update
identify the measured benchmark. See the validation note for the graph
pool limit used in both arms.

## Matched widths, traffic and frontier capacity

- `matched.jsonl` contains slowest-rank timings for the matched full depths of each integrated comparison on Hamming. Trial peaks repeat across depths.
- `wire.jsonl` covers every release depth. The `matched` flag marks the timed comparison. Byte counts are logical, non-self sends summed over ranks. `wire-trace-report.json` contains the separate ordered-byte comparison with instrumented counts.
- `frontiers.jsonl` reports two-buffer and single-frontier full layers at the respective planner ceilings, with compact transport and the same placement. `frontier-cube-report.json` includes the separate, equal-width comparison. Array entries follow rank order.
- Public per-run JSON summaries contain the original source commit and the measured counts. The accompanying validation note links the corresponding workflows and describes which knobs were fixed.
- `retired.jsonl` compares disjoint storage with reuse after exact selection. Rows with `measured=false` give the same run's control admission. Their physical counterparts are in `frontiers.jsonl`. The other rows include the full natural layer at each new working ceiling.
- `selector.jsonl` contains the version 2 on-device calibration observations and the separate actual full-depth median. [The selector report](../../docs/validation/beam-pipeline-audit.md) distinguishes these measurements from the subsequent CPU tests of component pricing and expected work.

## Folded inputs, hashing and working width

[Methods and interpretation](../../docs/validation/beam-pipeline-audit.md)
cover the native computation, profile selection, comparisons and recovery.

- `projection` and `hash` each contain both arms of a separate paired
  experiment on two RTX 3060s. Keep the first full depth as the warmup
  when reconstructing medians. Use the maximum of the rank times for a
  layer. The search wall, peak use, geometry and correctness fields repeat
  across depths within an arm. They should never be summed over layers.
  The projection proof counts output slots, including inactive tails.
  The hash experiment holds the packed input fixed. The two controls
  come from different leases. Compare arms within a run.
- `working` gives paired fresh half and full widths followed by the
  deployed search. All widths count global parents. Each measured
  retention range combines endpoint bounds and has no joint coverage
  guarantee. The two original reporter failures occurred after execution.
  `collector_run_id` identifies the successful hosted use of those
  archived profiles and workers. LRX used the original input kernel.
  Cube555 measured and applied the rank-local projections. The runs
  compare throughput only.

## End-to-end and calibration measurements

All rows identify the GitHub Actions run and the source revision. Each run used
two RTX 3060 devices on one host. Timings are in seconds unless a field names
another unit. A full depth uses the slowest rank. Use each per-call field once.
Changing the instance, inference path or geometry can change the outcome.

| Table | Unit and scope |
| --- | --- |
| `reference` | One trained Cube555 call. A seed run supplied the evidence for the paired reuse and repeat calls. The reference time on a reuse row describes the previous observation. |
| `kernels` | One full LRX layer per implementation. The packed projection and the parent hash change can be separated. |
| `categorical` | One full Cube555 layer per input implementation. The proposed path scatters directly into the final input dtype. |
| `merge` | One full LRX layer per bank reduction path. Finalize times are in milliseconds. This candidate remains experimental. |
| `cls` | One rank and input size. A changed integer key rejects the proposed transformer simplification for exact use. |
| `boundary` | One regular search followed by a diagnostic half-width comparison. The half-width measurement was unavailable during selection. |
| `ordinary` | One full layer in the earlier unpaired width run. The wall time includes its own calibration. |
| `staging` | One of seven full LRX layers on each side of the same-width comparison. Keep all seven for this median. The single-slot control reused the measured inference profile. |
| `lifetime` | One complete calibration of the same native MLP at twelve sizes per rank. Matching keys count the entire pair once. |
| `eager` | One workspace request on each of two resident LibTorch processes. The subsequent ordinary search is reported once across the three rows. |

For `kernels`, `categorical` and `merge`, use the rows with `warmed=true` to
reconstruct medians. Ordered-state comparisons and short path replay use
separate validation inputs whose widths are reported separately from timing.
In [run 52121731191](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52121731191)
the two searches and native calibration comparison completed before a later
eager diagnostic attempted to use an exported binary directory as a CMake
build tree. Both tables retain the failed workflow status. Neither measures
the eager backend. Neither search solved the reversed permutation in 36 moves.

The [dedicated eager run](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52126328750)
used the public LibTorch preparation path and two disjoint cycles of lengths
59 and 61 advanced together by +1 or −1. The workspace probe was separate
from the search. Its peaks describe CUDA allocator reservations per process,
while `staging` sampled device-wide memory. The depth budget was 127, and
the search ended after five moves before any full layer. The independent
replay succeeded. This trial checks capacity and restoration, not throughput
on a saturated layer.

## Published measurements

The [public dataset](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBeamSearch-results) includes the original configurations
`routing`, `layers`, `capacity`, `wire`, `frontiers`, `matched`, `retired` and `selector`.
The first [published snapshot](https://huggingface.co/datasets/TryDotAtwo/MultiGPUBeamSearch-results/tree/c2c6c205b6dd373f78911efe12e2bb6e148ada0f/measurements/owner-exchange-20261226) contains eight tables and their notes.
The [publishing job](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51983281598) read back all ten uploaded files anonymously and compared their bytes.
See the [source reports](https://github.com/TryDotAtwo/MultiGPUBeamSearch/tree/b7f1d4df3251849543a6922906c017dbea2cbfab/test_results/owner-exchange-20261226) for the associated JSON summaries.

## Automatic inference scale

- [Two RTX 3060 searches](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52135492038)
  produced `envelope.jsonl`. Each row represents one full depth.
  Rank durations are paired. The maximum is the elapsed depth time.
  Sum peer bytes across depths, never across ranks a second time.
  Wall time, calibration, memory peaks and shared preparation repeat on
  every depth. Count shared preparation once for the entire pair.
- The [placement logs](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52141184575)
  supply `moved` on rank zero. Subtract a 16-byte request and a 128-byte
  response per moved state from summed `final_payload_tx`. Each remaining
  64 bytes encodes one remote history record in this build. The derived
  `history_bytes` is included in the final payload. Logical peer bytes
  exclude local copies and wire overhead.
- `envelope_timings.jsonl` contains arrays of slowest-rank inference
  samples for each tested batch. The separate matched probe compares equal
  parent counts. Its key agreement applies only to the reported cohort.
  Count its time and key count once across both arms.
- Width discovery, cache state and run order also differed. See the
  [audit](../../docs/validation/selection-domain-audit.md) for timing boundaries.

## History transfer and physical admission

[History comparison](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52423376813)
uses the ordinary fixed-width native runner on two RTX 3060 GPUs with
an untrained Hamming scorer. Both arms use a single frontier, birth placement,
compact candidate exchange and the same device-to-host history encoding.
Only transport of the selected backpointers changes. In `history_transfer.jsonl`
each arm has one row per depth. Peer bytes exclude self and transport framing.
Worker and wall times are per arm, repeated for reference. Never sum those
fields across depths.

At K = 2,097,152 on Cube555, both arms produced the same 10,932,929 decoded
backpointers in rank and slot order over nine depths. Ordered digests cover
the decoded records. No extra full GPU frontier snapshot was taken. An
independent directed rotation fixture replayed 30 solutions per arm,
15 through a remote ancestor. The first depth with a full input was index 5.
Use indices 6, 7 and 8 for the slowest-rank median.

| Measure | 64-byte transfer | 4-byte transfer |
| --- | ---: | ---: |
| Logical bytes between peers, all nine depths | 1,240,638,208 | 912,484,452 |
| Median full layer, s | 3.66066 | 3.60251 |
| Median host finalization, ms | 198.571 | 120.199 |
| Median device-to-host event, ms | 5.04416 | 5.03555 |
| Arm wall time, s | 17.905 | 17.422 |

This is a single ordered pair. It measures a byte saving and a timing
difference on this input. Device-to-host records remained four bytes.
Separate preparation took 269.19 s. The later capacity diagnostic admitted
79,405,056 parents in 7.94 s and then failed before its first search because
the NVML sampler had no initialization reference. Its startup result alone
does not establish a saturated layer time. The host was released. See the
[benchmark](../../tools/benchmark_history_transfer.py) and the
[selection audit](../../docs/validation/selection-domain-audit.md).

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

## Remote publication

The account owner can run [one-time setup](../../tools/bootstrap_beam_publisher.py)
in a private cloud session with `huggingface_hub==2.8.0`. Sign in only on
Hugging Face. The session checks the account and creates the public
`TryDotAtwo/MultiGPUBeamSearch-results` dataset if missing. It grants content
write access only to pushes to `codex/publish-owner-results` in this project
running `.github/workflows/publish-owner-results.yml`.

After setup, fast-forward the publication branch to a reviewed revision.
[Trusted Publishing](https://huggingface.co/docs/hub/trusted-publishers)
exchanges the GitHub identity for a temporary dataset credential. The
[workflow](../../.github/workflows/publish-owner-results.yml) sends only the
listed JSONL tables and their notes from GitHub-hosted Linux. It reads the
published bytes anonymously at the returned Hub revision before reporting
success. No personal token is stored in the repository or passed to GPU hosts.

An earlier [scaling dataset](https://huggingface.co/datasets/TryDotAtwo/multigpu-beam-rtx3060-scaling-20261004)
uses a separate, dated protocol.
