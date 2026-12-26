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

## Remote publication

The project workflow `publish-owner-results.yml` reads only the measurement
tables and this note from the checked-out revision. It uses the
[Hub upload client](https://huggingface.co/docs/huggingface_hub/en/guides/upload)
on GitHub-hosted Linux. A repository publishing credential with dataset write
access is necessary. The workflow verifies the public bytes at the returned
Hugging Face revision and reports its link only after successful verification.
An earlier public [scaling dataset](https://huggingface.co/datasets/TryDotAtwo/multigpu-beam-rtx3060-scaling-20261004)
has a separate, dated experimental protocol.
