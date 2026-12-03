## 2026-12-03 - Snapshot explicit prepared runners in Rust

- Verify and publish the runner, optional calibration executable and existing build sidecar together for the public prepare_native entry. Preserve the basenames, source permissions, metadata and prepared API.
- Exercise the installed API with both executable pins and with separately changed runner and helper bytes. A failed copy leaves the preparation error record without a published bin directory.

## 2026-12-03 - Check cancellation during scheduled model admission

- Check rank cancellation and the existing admission deadline between reads of each pinned model, input, and runner file. Bound shared failure polling to the existing admission cadence during a file read.
- Keep the original rank failure reason and pin formats. Hash and parse the same ensemble manifest bytes. Exercise cancellation within one multi-block weight, followed by successful verification of the same pin.

## 2026-12-03 - Admit Pancake GNN backbones in Rust

- Stream the exported TorchScript backbone through the shared Rust file reader and check its checksum and aggregate artifact digest. Preserve graph admission, Torch export, file pin order and compatibility with existing artifacts.
- Exercise the installed public exporter and preparation path. Keep TorchScript output parity and prove matching legacy pins and rejection of a modified backbone.

## 2026-12-03 - Admit shared Cube444 weight files in Rust

- Verify the existing Cube444 bundle's checked file bytes, FP32 range and integer index rules through the same streaming Rust reader as Cube555. Preserve the ordered TSV and two logical ensemble heads that share one snapshot.
- Exercise the public installed path with bound files, match the legacy digest and pins, and reject wrong indices, overflowing values and truncated weights even with updated SHA-256.

## 2026-12-03 - Admit Cube555 ensemble artifact files in Rust

- Stream and verify the five bound files for each Cube555 MLP and Transformer member. Check readout lengths and finite FP16/FP32 values against the hashed bytes. Preserve the ensemble digest, file pins and ordered graph checks.
- Exercise the installed public ensemble preparation with both exported member types. Compare the old-wheel result and reject nonfinite or truncated readouts with valid checksums.

## 2026-12-03 - Admit standard MLP tensor files in Rust

- Compute the native MLP tensor listing, check sizes and finite FP16/BF16 values, and derive the exact artifact digest and optional file pins in one bounded Rust operation. Keep the existing manifest and Torch export adapters.
- Exercise the installed preparation entry with built-in MLP and ensemble artifacts and compare the admitted files, sizes, pins, digest and malformed-weight errors with the old-wheel scanner.

## 2026-12-03 - Drive full-frontier refinement rounds in Rust

- Select the next measured center and stop in Rust for the public full-frontier option. Preserve the global and per-round comparisons, exact frontier widths and existing reports.
- Exercise two refinement rounds through the installed wheel and compare the selected profile, tested cohort and stop reason with the compatibility path.

## 2026-12-03 - Deliver the staged permutation wheel over SSH

- Send the tested archive to a fresh guest directory, verify its digest before execution and keep bounded diagnostics on success and failure. Validate physical results with the existing source, wheel, rank and run checks.
- Rehearse the same transport commands on hosted Linux with the staged wheel. Check the installed fixture, a physical-mode rejection on CPU and an expired deadline before upload.

## 2026-12-03 - Select measured-pressure component challengers in Rust

- Preserve the service regimes, stable family order, flush filter and four-challenger limit used by ordinary downstream calibration. Keep the existing proposal geometry and schedule estimates.
- Exercise the real candidate callback with the installed extension and compare its output with the old-wheel path across all four service regimes.

## 2026-12-03 - Schedule public permutation component calibration in Rust

- Schedule the baseline, exact-width candidate trials and one unstable-baseline retry in Rust. Keep the existing planning and measurement adapters, compatibility estimator and public report.
- Compare the installed driver with the old-wheel path. Cover a narrowed candidate, an admission refusal, planner release before measurements and deadline expiry before retry.

## 2026-12-03 - Project the public permutation result in Rust

- Use the Rust runtime for status, replay and scoring fields, and for result length and path visibility. Keep the independent replay and existing CayleyPy object and metadata layout.
- Verify a hidden path with a reused installed session, solved and exhausted trivial requests, and old-wheel compatibility.

## 2026-12-03 - Score public permutation component measurements in Rust

- Use the shared Rust arithmetic for Stream 3, Stream 4, NCCL and union costs from measured rank receipts. Return the median estimate and all five aligned repeats together for tuning and baseline retry. Retain the Python evaluator for older wheels.
- The installed-wheel test compares both evaluators on three ranks with an uneven transport volume, a retry, an exact frontier width and a transport plateau.

## 2026-12-03 - Own public permutation cancellation in Rust

- Carry one Rust operation gate from public preparation through deferred publication. Preserve resident rank cancellation, the Torch handoff boundary, and old-wheel cancellation behavior.
- Exercise cancellation before rank launch and at result publication through the installed public session, including the old-wheel compatibility path.

## 2026-12-03 - Qualify public permutation inference cohorts in Rust

- Check rank coverage, common measured work and repeats, compute reserve and order calibrated candidates in Rust before fixed-width admission and maximum-width seeding. Preserve the public telemetry gates, estimator and stable ties.
- Compare the installed route and compatibility reader with a two-rank capacity rejection and tied valid challengers at the same requested width.

## 2026-12-03 - Move public permutation capacity discovery to Rust

- Use the existing Rust capacity loop and all-rank planner for symbolic beam width and explicit fixed-width diagnostics. Keep the public flush rule, probe accounting and report schema, with the Python path available for older wheels.
- Exercise the public fixed-width diagnostic on two CPU fixture ranks with distinct shard limits. Compare the installed Rust route and legacy fallback against the same exact search probes and working flush selection. Reuse the Rust signal bridge for interruption during rank planning.

## 2026-12-03 - Verify prepared permutation model files before CLI launch

- Collect pins from the existing model verification pass. Bind the private snapshot and effective loader paths for model and ensemble jobs without changing aggregate artifact identities or the v1 envelope.
- The installed CLI rejects a same-length change in an MLP or second ensemble member. An ensemble job with a changed primary loader path also fails before ranks start.

## 2026-12-03 - Bind the prepared permutation CLI to its native image

- Mark managed version 1 jobs at the Rust writer. Each worker verifies its executable and opens the pinned native library before loading the CUDA ABI. Existing version 1 files keep their loader semantics.
- Through the installed CLI, reject a changed but ABI-compatible fixture, accept it through the legacy job, and replay the prepared result after restoring the pinned bytes.

## 2026-12-03 - Stop direct local permutation ranks when their owner dies

- Arm the existing Linux parent-death signal for direct ranks launched through an explicit prepared runner. The scoped Rust supervisor owns these children through completion.
- Run both public owner-death scenarios by explicit pytest node in installed-wheel CI. Source-only jobs skip these cases before spawning an owner without an installed wheel.

## 2026-12-03 - Bind resident permutation ranks to the owner process

- Start an independent Linux owner watch before loading the runtime image, using a process pidfd or a parent-identity check on hosts where pidfd is unavailable. Kill only the affected rank on owner death, including while a native call is blocked.
- Reuse the installed public Python session for two calls and kill its Python process after two successful requests. Confirm both live resident PIDs exit.

## 2026-12-03 - Stop the scheduled native rank if the Rust supervisor dies

- Arm the Linux parent-death signal before exec and reject a parent that exited during spawn. Keep the existing signal and process-group cleanup while the supervisor is alive.
- Kill the installed Rust rank supervisor after two native test ranks start under torchrun. Check the old child with a pidfd and reuse the prepared job for a successful attempt.

## 2026-12-03 - Publish the final permutation guest status with its diagnostics

- Record the launcher exit status after result collection. Preserve a native failure and report failed collection after a successful native run.
- Include the Rust admission record with both rank logs. Run the real guest wrapper on hosted CPU with a successful synthetic search and an oversized snapshot that fails collection.

## 2026-12-03 - Exercise the prepared Rust scheduler path in permutation acceptance

- Keep the loaded-state mismatch in the raw command test so native admission can reject it. Route the healthy torchrun search and replay through the installed Rust job publisher and supervisor.
- Check that both ranks report the same admitted job and launch its pinned binary. Require the admission digest when validating a new standalone external torchrun report.

## 2026-12-03 - Isolate scheduler retries for prepared permutation jobs

- Isolate Slurm requeues by the exported restart count in Rust and the compatibility supervisor. Cover the same job and step IDs under attempts zero and one.
- Exercise one automatic fixed-size restart with real two-worker torchrun and an installed wheel. Keep the prepared job, stop both failed-attempt children, and verify the new attempt's placement and shared path.

## 2026-12-03 - Prepare a pinned scheduler job from staged files

- Add the installed `multigpubeamsearch cluster-prepare` command. Resolve graph and model paths relative to the spec, derive model inventories with the admission rules, and publish a new job atomically.
- Exercise the output through both installed rank entry points. Reject changed model bytes before either child starts, then use the same job after restoring the original model.
- Reject a named pipe supplied instead of a job before it can strand a rank. Exercise peer shutdown and reuse of the scheduler run ID on the following attempt.

## 2026-12-03 - Bind actual model files for prepared scheduler jobs

- Require a complete pinned weight tree and support an optional pinned blend tree. Derive native loader paths from the verified local copies, bind ensemble members to their staged tree, and preserve raw-command compatibility.
- Check same-size weight changes, unlisted model files, overrides, and an externally referenced ensemble member before either rank can launch. The retry confirms that the installed entry points pass the pinned base and blend files to the native command.

## 2026-12-03 - Agree on a prepared scheduler job before native launch

- Add `cluster-rank --job` and route the installed Python scheduler entry to the Rust branch for this mode. Verify the pinned runner and declared inputs, agree on the job at rank zero, then launch the existing standalone CUDA runner.
- Check a mismatched beam and an invalid input pin through both installed entries. Verify that failed admission starts neither child and a fresh matching attempt consumes the requested inputs.

## 2026-12-02 - Report invalid Rust scheduler placement to peers

- Publish the existing failure marker from Rust when local torchrun or Slurm placement is invalid and the attempt and global rank can be claimed. Keep the first failure and preserve existing launches on a duplicate claim.
- Exercise both installed Rust scheduler entry points with two processes, a rejected placement and a clean retry.

## 2026-12-02 - Commit the configured Rust session result after acceptance

- Retain the native outcome in Rust until the Python session accepts terminal, width and preparation metadata. Publish it atomically for both fresh and reused calls.
- Exercise cancellation and a failure after the real terminal receipt through the installed public permutation search. Check output files, recovery and worker reuse.

## 2026-12-02 - Reap the whole Rust-owned scheduler rank on failure

- Start Linux scheduler rank commands in an isolated process group. Preserve the leader PID until the Rust supervisor has signalled the group, including when the leader has already exited.
- Exercise peer failure and leader exit with a TERM-resistant subprocess through the installed Python Rust worker and native rank CLI. Check the first failure, process termination and the next attempt.

## 2026-12-02 - Exercise the compiled permutation consumers in the source suite

- Use a real ordered graph contract in the runner protocol fixtures. Keep the existing checks on CSV serialization, model snapshots, rank log collection and replay.
- Test NCCL identity changes through the actual managed runner cache with a CPU fixture for CMake. Check reuse for unchanged bytes and a new build key and executable path after a same-size library change.

## 2026-12-02 - Respect cancellation at resident request and outcome publication

- Observe cancellation before resident requests and final outcomes become visible. Cancelled requests leave no pending request file, and a signal during the final log merge leaves no success outcome.
- Preserve a prepared CLI result already committed before a signal during rank cleanup. Exercise SIGTERM during an active ABI fixture request, during the post-receipt log merge, and after publication in the installed CPU wheel.

## 2026-12-02 - Keep permutation session cancellation available to Python callers

- Release the GIL while the compiled session's `pids` and `closed` getters wait for the Rust session mutex.
- Exercise both observers during an active request through the installed public session. Check cancellation, rank cleanup and a fresh search with one and two fixture ranks.

## 2026-12-02 - Restore the shared hosted CI gates

- Apply the workspace formatting reported by hosted Rust CI.
- Keep the installed build-fixture log in the runner's temporary directory. Save the public SM86 ABI layout before printing it. Preserve the build exit status and the existing failure diagnostics.

## 2026-12-02 - Preserve Slurm task ranks and the legacy resident contract

- Use the task identities reported by Slurm when the step exports `SLURM_GTIDS`. Keep the block-position check for environments without the list. Test cyclic placement and reject conflicting or malformed lists before launching a rank.
- Retain the small native frontier snapshots alongside the rank logs so the accepted global cutoff can be checked after the instance is gone.
- Exercise legacy resident result transfer through the real worker adapter constructor. Keep the five source checks for matching job, one-shot consumption and malformed or failed completions.

## 2026-12-02 - Include the public Rust CLI in permutation GPU acceptance

- Launch the installed command from a job emitted by the public preparation API on each physical topology. Independently replay the solved LRX(4) path and check the LRX(5) B=3 frontier against the same independent cutoff oracle used by the persistent Python API.
- Match the new CLI cases to the observed CUDA UUIDs, loaded Rust worker/library and ordered survivors. Reuse the existing standalone verifier and keep reports from the combined CNOT campaign compatible.
- The hosted wheel check exercises the CLI invocation through the resident ABI fixture. Physical execution remains a separate gate.

## 2026-12-02 - Expose prepared permutation search through the installed Rust CLI

- Export a v1 job from the public managed search preparation. Share the resident launch identity, final beam width and runtime controls with Python search. Rust writes the file with exclusive publication.
- Add `multigpubeamsearch search --job` to the wheel. Execute the bundled Rust command directly to preserve signals and rank cleanup.
- Check that the preparation cache will leave the output directory fresh for the Rust command.
- Exercise the emitted file outside the checkout with two native ABI fixture ranks, independent replay, fresh output, repeat refusal and exclusion of unrelated ambient environment. Exercise the existing CLI cancellation and legacy job fixtures through the installed command.

## 2026-12-02 - Retain the permutation rank launch in the Rust session

- Configure the ordinary installed permutation session once with its bound launch and admitted budget. Submit successive starts to Rust without rebuilding or resending the session identity and command.
- Release the previous rank group before replacing the configuration. A rejected replacement leaves no retained launch. Preserve the older wheel path and prepared job format.

## 2026-12-02 - Carry one permutation depth budget into the Rust rank session

- Resolve the forward depth and touch-BFS bound once per public search and carry the admitted budget through preparation. A matching extension keeps the Rust value through resident launch and checks its depth, generator count and touch configuration against the session request.
- Preserve the six result fields, the previous extension resolver and the prepared file format. Direct preparation without a search and older extensions retain their validation paths.

## 2026-12-02 - Build and admit the resident CUDA library in Rust

- Use the managed runner's Rust CMake and process supervision for the resident shared library. Preserve its cache path, receipt, trace upgrade, target names and older-wheel compatibility.
- Inspect the library in a separate worker under Rust supervision. Separate stdout JSON from stderr, validate layout and bind worker and library bytes before publishing the build receipt. The installed fixture checks trace upgrade, cache reuse, bad layouts and tampered library bytes.

## 2026-12-02 - Give Rust ownership of the managed CUDA runner build

- Use one Rust transaction for the managed runner cache key and admission, build lock, supervised CMake configure and build, executable digests and atomic receipt. Preserve the existing cache key bytes, CMake options, receipt fields and command logs.
- Keep toolchain and model observations in the Python adapter and preserve the explicit runner and legacy wheel paths. The hosted installed-wheel fixture exercises a configure timeout, successful retry, cache reuse and rejection of a changed executable through normal runtime preparation.

## 2026-12-02 - Run the staged permutation wheel from an unpacked guest payload

- Add a guest entry that checks the requested wheel source and runs the launcher from that producer bundle. Keep its exit code, delivered acceptance report, and selected build and rank diagnostics under the transport result directory. A fresh work directory keeps diagnostics tied to the current attempt. Collector failures preserve a failed launch's exit code.
- Exercise the archived and unpacked payload on hosted Linux using the installed two-rank CPU fixture. Verify diagnostics on success, on physical mode's two-GPU precondition failure, and on corrupted CUTLASS.

## 2026-12-02 - Bind external torchrun acceptance to observed CUDA ranks

- Record active CUDA device UUIDs and native PIDs after the cluster admission vote, only when the external acceptance launcher requests the observation. Reuse the ordinary two-device smoke runner without enabling depth or frontier diagnostics.
- Require the standalone physical report to carry the paired admission failure and replayed recovery from the same run, wheel and prepared binary. The recovered ranks must observe the same GPU pair as the saturated public search.
- Keep the matching launcher and verifier from the wheel producer when staging. The combined CNOT campaign can continue using permutation reports without the optional torchrun case.

## 2026-12-02 - Cancel a public Rust permutation session during preparation

- Accept cancellation from public native dispatch through result assembly. A request during preparation is kept until the preparation returns, then prevents worker launch and closes the session.
- Commit the Torch handoff before entering its callback. A pending native cancellation prevents fallback. Explicit Torch searches keep their previous behavior.

## 2026-12-02 - Reap resident permutation rank groups after a rank exits

- On Linux the Rust session observes rank exit without reaping its leader. Shutdown keeps ownership of the group ID until it has signalled any remaining descendants, then reaps the leader.
- The hosted resident test covers a failed rank with a live child and verifies that the session terminates that child as well as the peer ranks.

## 2026-12-02 - Stage the tested permutation wheel and its pinned CUTLASS

- Reuse the successful wheel artifact in a hosted staging job. Include the compressed CUTLASS source pinned by that wheel. The standalone launcher checks the archive and extracts it before invoking the same verifier.
- Exercise the staged entry from a clean CPU directory and reject corrupted CUTLASS before unpacking. The bundle still requires the host CUDA development toolkit and runtime dependencies for physical acceptance.

## 2026-12-02 - Exercise the external permutation launcher from the installed wheel

- Add a two-rank torchrun admission and retry to the standalone wheel check. Reuse the prepared two-GPU executable, weights, input files, and NCCL library. Require the native input-mismatch error under a deadline, then two completed ranks and an independently replayed solution in a fresh attempt.
- Rehearse the installed Rust rank supervisor on hosted CPU with a deterministic child fixture and the same launcher and result checks. The physical mode uses the actual native executable and NCCL.

## 2026-12-02 - Check the inputs loaded by permutation cluster ranks

- Bind the existing NCCL startup vote to the loaded center, ordered generators, move names, and one-shot start and target. Keep all previous geometry checks and the 22-word packet. The version field distinguishes the previous packet layout before the first search collective.
- Exercise the production packet and comparison on hosted CPU with reordered moves, differing endpoints, different labels, padding, and the previous packet layout. Repair and resident startup bind the graph and move names, with actual endpoints selected later in their own protocols.

## 2026-12-02 - Decode direct permutation results in Rust

- Use the existing Rust terminal parser after direct local rank supervision, including the prepared executable path. Keep the existing result fields and graph replay at the Python API boundary. Older wheels without the parser use the Python compatibility parser. A Rust rejection surfaces as a search error.
- Extend the installed two-rank prepared runner fixture to check both public entry points, reject contradictory rank outcomes, and exercise the older-wheel parser fallback.

## 2026-12-02 - Compile the default RTX 3060 path with CUDA Torch

- Reuse the installed wheel sm86 job with the actual runtime builder and default autotuning. Supply only RTX 3060 device properties on the hosted CPU runner, compile the selected CUTLASS runner and its Torch calibration helper with CUDA 12.8, and inspect the real Rust-loaded CUDA ABI.

## 2026-12-02 - Report external rank cancellation after a successful child exit

- Publish the shared failure marker if the Python signal handler interrupts an external Rust rank even when its child has already exited successfully. Preserve the signal return status and the first failure reported by any rank. Extend the installed CLI signal test to order the child and Rust thread exits before the Python cancellation.

## 2026-12-01 - Compile the installed permutation wheel for sm86 on hosted Linux

- Add a manual hosted compilation check that reuses a successful installed wheel artifact. Build the saturated fixture's CUTLASS production runner and CUDA shared library with trace support from the wheel's sources. Inspect the library layout using the installed Rust worker. This check covers compilation and ABI loading without physical GPUs or CUDA Torch calibration.

## 2026-12-01 - Validate standalone permutation wheel reports

- Use the same paired CUDA report validator in the standalone permutation wheel bundle and the combined campaign. Bind the saturated and smoke results to the source, installed wheel and run ID. The standalone validator requires only Python's standard library and checks the exact cutoff, replay, rank identity and session reuse evidence.

## 2026-12-01 - Enforce the permutation CUDA ABI in Rust

- Share the permutation layout contract between the isolated worker's ABI report, Python build preparation and resident ranks. Check the returned C ABI header, state storage, generator count, and candidate and hash layout. Each Rust rank checks its loaded library against the admitted graph and the declared build alignment before creating a GPU context. Handwritten jobs that omit build shape retain support for valid library alignments. Keep the ABI report and Python compatibility path for older extensions.

## 2026-12-01 - Supervise native CMake commands in Rust

- Use the Rust process owner for lazy runner and native library builds from the installed wheel. Preserve the CMake arguments, working directory, command and combined output logs, timeout errors and bounded process-group cleanup. Keep a background reaper if the killed build leader is still blocked in the kernel. Retain the Python launcher for environments with an older or unavailable extension.

## 2026-12-01 - Bind prepared permutation ranks in the Rust runtime

- Derive CUDA visibility, device order and the NCCL rendezvous from the prepared session and its launch directory for both the Python API and the Rust CLI. Keep the rendezvous for the lifetime of the rank group. The installed-wheel fixture observes these values inside both rank processes, including a repeated request on the same workers.

## 2026-12-01 - Share permutation launch admission across Python and the Rust CLI

- Use the Rust start-state decision and forward/touch depth budget in the installed Python API and prepared Rust launches. Skip worker and output-directory setup for an already solved start or zero-depth request. Apply the existing five-bit suffix packing limit to prepared jobs after depth clipping.

## 2026-12-01 - Verify loaded MLP weights before publishing resident results

- Let the Rust session check the existing native host-binding receipt from each rank before the first outcome is written. Keep the verification with the live worker group. Preserve the Python log check for legacy runtimes and the existing opt-in scope. The installed two-rank fixture covers missing, wrong, and duplicate receipts and a successful retry in the same public session.

## 2026-12-01 - Run a prepared permutation job from the Rust CLI

- Add `beam-runner search --job PREPARED.json` for one local rank group. Reuse the typed session, graph binding, native replay and teardown. Apply the admitted width, selected CUDA devices and fresh NCCL rendezvous. Cover the installed binary with two CPU fixture ranks and verify shutdown on SIGTERM.

## 2026-12-01 - Bind the resident solve command to its Rust job

- Derive resident worker arguments, touch-BFS limits, and collection policy from the effective width and typed session options before starting any rank. Check that a fixed-width job uses the requested beam. Older wheels and raw launch callers can use the established command API.

## 2026-12-01 - Apply measured permutation inference batches in Rust

- Derive runner environment and microbatch metadata from one checked Rust projection for each measured batch. Reuse the accepted candidate's environment after capacity admission and preserve the final pipeline row budget and global beam width.
- Exercise the installed Python entry on two supervised ranks. Check the initial measurement, capacity rejection, accepted reserve, old-wheel compatibility, and propagation of errors from the Rust projection.

## 2026-12-01 - Bind strict permutation results to the loaded resident image

- Verify the running Rust worker and native library against the prepared build before starting each strict resident rank. The worker loads the hashed library through the same Linux file descriptor.
- Record verified digests in the existing completion receipt. Match them to the actual supervised PID and request sequence at every rank, including a reused session.

## 2026-12-01 - Prepare private permutation runtime artifacts in Rust

- Verify and publish the run-private production runner and NCCL library in Rust. Keep the loader path, file modes, and result directory checks at the boundary before any planner or solve rank launches. Older wheels retain the established host adapter.
- Check the installed public path against stale runner and NCCL digests, a linked result directory, and a preexisting runner. Verify that failed preparation leaves diagnostics and preserves existing paths.

## 2026-12-01 - Preserve strict tracing in the resident CUDA library

- Bind the resident shared-library configure flag and cache receipt to the verified runner's acceptance trace mode. Rebuild an exact legacy trace-enabled runner library that was previously configured without instrumentation.
- Read the active GPU UUID through CUDA Runtime device properties. In strict single-rank traces, measure pre-cut eligible counts separately from the records retained for history, matching the two-rank proof.

## 2026-12-01 - Correct strict permutation runner admission

- Use the module-level regex implementation when validating build and runner digests before launch. The installed prepared-runner regression binds the same acceptance identity to both solve ranks and verifies that the planner receives none of the acceptance trace environment.

## 2026-12-01 - Move public Stream 1 sweep control to Rust

- Drive the installed permutation calibration's coarse probes, capacity-only fallback, deadline, shared-profile stop and refinement scheduling from the Rust runtime. Keep the existing per-rank measurement and telemetry formats and Python compatibility for older wheels.
- Exercise both installed probe transports and a non-power-of-two refinement winner. Verify the full deadline and rank cleanup when the baseline reports either capacity or numerical failure.

## 2026-12-01 - Own measured inference admission retry in Rust

- Use the same capacity-only retry loop for public retained inference and the Rust-native calibration path. Keep the public measured order, reserves, receipt format and admitted rank cohort.
- Exercise the public fixed-width path with both a capacity rejection and an invalid rank receipt. An invalid receipt closes the rank group and stops before retry or solve.

## 2026-12-01 - Prepare maximum-width permutation solves under the Rust phase plan

- Run bootstrap, exact inference refinement, the measured full step and the working-width comparison in the Rust-controlled order. Rebuild the solve command at the selected width while retaining the measured profile.
- Verify fresh and cached working-frontier selection, the older wheel route and failure evidence at the public prepared search entry.

## 2026-12-01 - Prepare fixed-width permutation solves under the Rust phase plan

- Carry the requested width through diagnostic capacity, retained inference admission, downstream tuning and solve command selection. Hold the admitted planner across downstream measurement and close it on either outcome.
- Exercise the public prepared runner with a rejected two-rank batch, a retained rank cohort, a successful exact-width search and downstream failure cleanup.

## 2026-12-01 - Select measured public calibration profiles in Rust

- Use the same seed, bootstrap order, timing cohorts, rejection reasons and 2% full-step or 5% component threshold at the installed Rust boundary. Keep custom statistics options and older wheels on the existing Python path.
- Compare the public full-frontier result to the Python reference, including the slowest rank, a throttled candidate, a failing baseline and a cohort whose interval depends on the seed.

## 2026-12-01 - Select full-frontier calibration challengers in Rust

- Use the installed Rust runtime to order the coarse and refinement shortlist by downstream service work and worst-rank memory. Keep equal-metric trials in input order, preserve the baseline and leave the full-step timing decision in the existing path.
- Verify the real full-frontier calibration entry with tied proxy metrics, a repeated trial and a faster full-step baseline.

## 2026-12-01 - Run public downstream calibration cohorts in Rust

- Supervise the ranks used for full-frontier timing, text admission, and standalone component measurements. Share direct log and process ownership with Stream 1, while preserving the downstream candidate deadline and rank-ordered failure behavior.
- Keep Python profile policy, telemetry and result parsing. Exercise exact rank environment, odd frontier quotas, failure cleanup, and fresh-rendezvous retry through a hosted installed wheel.

## 2026-12-01 - Supervise public one-shot Stream 1 probes in Rust

- Run and reap each one-shot calibration cohort under Rust, including native CUDA Graph and LibTorch MLP helpers. Preserve each rank's exit status and combined log, partial measurements and the existing calibration and cache policy.
- Exercise both probe protocols on the installed wheel, including one-shot JSON followed by a nonzero exit, a delayed rank, SIGINT cleanup, and the explicit Python compatibility route.

## 2026-12-01 - Supervise public Stream 1 session probes in Rust

- Use the Rust rank pool for public ensemble calibration with `json-session-v1`. Keep the helper arguments, model inputs, calibration policy and cache schema. Older wheels and explicit Python-owned sessions keep the Python session provider.
- Keep completed rank measurements when a peer times out, distinguish allocation failures from failed numerical checks and restart only the failed rank. The installed fixture exercises CUDA OOM diagnostics and per-rank deadlines with CPU workers.

## 2026-12-01 - Use the Rust solve launch plan for maximum-width searches

- Apply the Rust pipeline profile patch before comparing working widths. Both numeric and maximum requests use the same launch planner. When the working comparison selects a smaller width, keep the profile and generate the command for the selected width.
- In the installed public search fixture, check the profile used during measurements and the final Rust command for cached and newly measured widths.

## 2026-12-01 - Select the measured maximum working width in Rust

- Share one bounded working-width decision loop between the public permutation API and native calibration. It checks compatible cached evidence first and measures at half the current width when needed, using the existing 80% throughput threshold.
- Keep receipt loading and measurement providers on the Python side. The installed public API test covers fresh and cached choices, callback errors, and delivery of the selected width to both CPU fixture ranks.

## 2026-12-01 - Reconcile maximum-width inference and admission in Rust

- The public `beam_width="max"` path uses the Rust refinement loop for exact-width inference measurement, capacity readmission and convergence. The existing measurement and admission providers pass their original reports through PyO3.
- Keep the round limit, telemetry refusals, callback exceptions and existing refinement metadata. The installed public test changes the admitted width once and verifies the separately measured working width reaches both fixture ranks.

## 2026-12-01 - Prepare the fixed-width permutation solve in Rust

- The installed Rust launch planner decides whether to apply the downstream calibration result, computes its microbatch metadata, and constructs the fixed-width command used by local and resident launches.
- Exercise the public prepared runner on two CPU fixture ranks with a selected component profile and a diagnostic result. Check the observed row budget, exact beam width, and legal replay through both Python entry points.

## 2026-12-01 - Launch a scheduled rank from the bundled Rust CLI

- Add `beam-runner cluster-rank` on Linux. It uses the same scheduler, path preparation, failure marker and rank process supervision as the PyO3 entry point.
- Exercise the installed binary with torchrun and Slurm environment fixtures, both local-rank flag spellings and SIGTERM cleanup. Cover Torch Elastic group termination when the native child exits successfully before the supervisor polls.

## 2026-12-01 - Prepare externally scheduled rank launches in Rust

- Resolve the executable and caller-relative shared and native input paths in the Rust launcher used by the Linux torchrun and Slurm Python entry point with `--engine rust`.
- Keep the prepared-launch ABI available to older wheels. The installed-wheel CLI test exercises executable lookup, missing paths and symlinks, and shared failure reporting. A rank-local input preparation error now stops its peers through the shared failure marker.

## 2026-12-01 - Run prepared permutation executables through Rust rank supervision

- Keep prepared and explicitly supplied executables on the local rank supervisor when the public API would otherwise create an implicit resident session. Their verified executable format lacks the resident shared-library ABI.
- Exercise `prepare_native` followed by package and CayleyPy method searches from the installed wheel. The hosted regression starts two CPU fixture ranks through the compiled Rust supervisor and checks log collection and legal replay.

## 2026-12-01 - Stage an installed-wheel CUDA permutation candidate

- Publish the tested Linux wheel with the standalone permutation verifier and its exact source revision. The launcher binds the wheel SHA-256, installs it into a fresh venv and uses its bundled native sources.
- Run the standalone launcher's CPU fixture mode on hosted Linux before publishing. GPU mode writes the paired 1/2-GPU report under `test_results/` and takes an explicit CUTLASS directory on the authorized host. It does not require private CNOT sources, models, or receipts.

## 2026-12-01 - Validate installed permutation fixtures before CUDA

- Generate the synthetic FP16 input matrix from graph geometry. The saturated LRX(5) case previously wrote LRX(4)-sized weights.
- Pass both synthetic models through model preparation in the installed wheel on GitHub-hosted CPU. The optional `permutation` suite checks the permutation path independently of CNOT.

## 2026-11-23 - Verify cancellation of an installed permutation Rust session

- Extended the installed-wheel NativeSession fixture to hold the active resident request, cancel it through the public API, and check coordinated worker shutdown and process reaping at one and two synthetic CPU ranks.
- The same fixture starts a fresh Rust-owned session after cancellation and independently replays its healthy result. The installed-wheel test step and full job passed on source SHA `b9dbc5fd67f7163451d423184cd5228ce116bd99` in [run 45165007141](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45165007141). This does not claim CUDA or NCCL execution.

## 2026-11-23 - Add public permutation session invalidation coverage

- Added an installed-wheel CPU fixture through `NativeSession.beam_search` for identical-request reuse, model-artifact invalidation, a separate geometry-only change, and independent replay at one and two synthetic ranks.
- The first workflow run after this addition did **not** select the new test name; that run is not pass evidence. Added its name to the focused pytest selector. The test step and full installed-wheel job passed on source SHA `c70ec46877bc8d5fcd088dc7ba0903fd61bfcbce` in [run 45159435499](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45159435499). No CUDA/NCCL behavior is claimed.


## 2026-11-23 - Verify public permutation NativeSession reuse through Rust

- Extended the installed-wheel CPU fixture through the public `NativeSession.beam_search` method at one and two synthetic ranks. Repeated identical requests retain Rust-supervised worker PIDs and advance the request count; changing graph geometry creates a fresh worker group.
- Checked both results with independent graph replay and confirmed that the compiled PyO3 `SearchSession` owns the rank group. CUDA kernels and NCCL were not exercised.
- The targeted session-identity step and full installed-wheel job passed on source SHA `9c1280155252850e4913b548ac21ba7dec1ede84` in [run 45157050381](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45157050381); Rust public-owner CPU checks passed in [run 45157049220](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45157049220). Physical CUDA/NCCL remains pending under the current pause.

## 2026-11-23 - Exercise the public permutation entry through Rust

- Added an installed-wheel CPU fixture for package-level `multigpubeamsearch.beam_search` at one and two Rust-supervised ranks using the compiled PyO3 `SearchSession`.
- Verified public dispatch selects the Rust resident owner, returns the expected rank metadata and unique worker PIDs, and produces a path accepted by independent graph replay. The fixture does not emulate CUDA kernels or NCCL; search behavior and numeric policy are unchanged.
- Installed-wheel validation passed on source SHA `d0a6fda1d5d6b685a98bb90b6098980a033cc3c7` in [run 45155692620](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45155692620), step “Verify installed Rust session identity and reuse”; Rust public-owner CPU checks passed in [run 45155692720](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45155692720). Physical permutation CUDA/NCCL remains pending under the existing pause.

## 2026-11-23 - Route one-GPU permutation launches through Rust

- Routed the public nonresident one-shot search through the same Rust rank supervisor used by multi-GPU runs. Rust appends the existing rank arguments and environment, owns timeout/cancellation and process-group cleanup, and preserves the established worker-log merge. Persistent sessions remain on their existing resident protocol.
- Added an explicit minimum-world-size capability. Matching wheels use Rust at world size 1; version-1 wheels without that capability keep the Python one-GPU compatibility path.
- Installed PEP 517 wheel, installed Rust supervisor, one-rank argv/environment/log contract, old-wheel fallback, and saturated permutation CPU acceptance passed on source SHA 86afff92cd705afb50cb011c4684151f88c042e2: [run 45145388328](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45145388328). Shared CPU/Gloo passed on the same SHA: [run 45145388385](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45145388385). Physical CUDA/NCCL remains unverified.

## 2026-11-23 - Supervise local permutation ranks from Rust

- Routed the public `local_launcher.run_local_ranks` through the installed Rust runtime. Rust owns local process startup, the existing rank arguments/environment and log paths, timeout/cancellation polling, and process-group cleanup; older wheels retain the Python compatibility supervisor.
- Added installed-wheel coverage from outside the checkout for two synthetic ranks and sibling cleanup after a rank failure. Search stages, kernels, NCCL, ordering and numerical policy are unchanged.
- Installed-wheel validation passed on source SHA `fd42ebca8d7486c92a7d3a26c98a7ea591cc6f8f`: [run 45131297173](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45131297173). Physical permutation CUDA/NCCL was not run.

## 2026-11-22 - Resolve permutation solution policy in Rust

- Added a versioned `beam-runtime` request for first/collect mode, extra collection depths, the collected-solution limit, and the result TSV path.
- Routed the public permutation runner environment through the installed Rust resolver after calibration. Preserved identical string values and the Python fallback for older wheels.
- Added installed-wheel coverage for collection and first-solution policy, invalid mode rejection, and compatibility fallback. No search, kernel, precision, or transport behavior changed.
- Installed-wheel validation and saturated permutation CPU acceptance passed on source SHA `c9b6e10b2f013d7fc243719d1d7316faba78b88b`: [run 45062575238](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45062575238). Physical CUDA/NCCL was not run.

## 2026-11-22 - Build fixed permutation launch environment in Rust

- Moved the public runner's puzzle, input, weight, history, and base BFS environment variables into a versioned `beam-runtime` function.
- Kept model-specific inference variables in the existing adapter and preserved the Python environment builder for older wheels.
- Added an installed-wheel regression for the actual Rust function through the public permutation environment helper and for the compatibility fallback.

## 2026-11-22 - Resolve permutation CUDA availability and device selection in Rust

- Added a versioned runtime plan that rejects unavailable CUDA before selecting process-local device indices, preserving existing explicit, `num_gpus`, graph-placement, and error rules.
- Routed the public permutation preparation helper through that plan. Kept Linux/torchrun checks and old-wheel compatibility in place.
- Added installed-wheel coverage for the real public Rust plan, compatibility fallback, and CUDA-unavailable short-circuit.
- Installed-wheel and saturated permutation CPU acceptance passed on source SHA `e4e96c452dba8b531c7de262f8f333b088a579c3` ([run 45058727951](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45058727951)); the shared Rust CPU/Gloo check passed ([run 45058728166](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45058728166)). Physical CUDA/NCCL was not run.

## 2026-11-22 - Test child CUDA mapping at its public boundary

- Kept the installed-wheel CUDA visibility test focused on the direct mapping helper now that the public child launcher uses the combined Rust child-environment plan.
- The end-to-end child environment test continues to verify the installed Rust resolver, filtering, selected CUDA mask, NCCL path, legacy fallback and error behavior.
- The current migration phase prioritizes permutation search; CNOT code and compatibility remain preserved while CNOT-specific development and acceptance are deferred.
- Installed-wheel validation passed on source SHA `1e8b88cf6f188171bbe583875a400fca9095c5f8` in [run 45056737762](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45056737762), including direct CUDA mapping, the public combined child-environment resolver, and saturated permutation CPU cases.

## 2026-11-22 - Move public cluster planning into beam-runtime

- The public multi-node `plan_cluster` adapter now delegates block rank placement, exact beam capacity and aligned shard geometry to a typed Rust plan.
- Kept the same Python API, validation limits and result dataclasses. Wheels without the Rust planning function keep the existing Python formula.
- Added installed-wheel assertions for the real public helper and legacy fallback, plus exact Rust CPU checks for uneven node sizes and overflow rejection.

## 2026-11-22 - Move permutation microbatch planning into beam-runtime

- Added a typed Rust request and plan for the existing integer microbatch formula; kept all alignment, capacity, row-limit, scalar-head, ensemble and environment semantics unchanged.
- The public Python helper now consumes the Rust plan and retains the old Python formula only when the installed extension lacks the API.
- Added installed-wheel assertions for the exact public helper output and old-wheel fallback.

## 2026-11-22 - Keep CNOT history edges typed across checked stages

- Generalized the Rust checked-stage boundary to coordinate a Rust-owned result value directly, while preserving the existing Gloo vote, diagnostics and cancellation behavior.
- Decoded the fixed history wire row into the runtime Edge type inside the same checked phase. This removes the Rust-to-Python-tuple-to-Rust roundtrip and keeps malformed-row failures on the common stage vote.
- Added installed-wheel Gloo cases that corrupt one rank's history row after broadcast on rank 0 and rank 1 in turn, then verify common error reporting and a healthy retry on the same group.

## 2026-11-22 - Carry one ranked CNOT request into native stages

- The Rust CNOT controller now passes its validated RankedCnotRequest into the native-stage adapter as one private PyO3 value.
- The controller regression asserts that this typed request reaches native-stage dispatch together with the admitted topology.
- The native stage derives rank, world size, mode, audit flag, and Rust search options from that request, then checks its topology against the live world before entering the search.
- The existing scalar extension arguments remain available to direct legacy callers. Tensor layout, scorer, collectives, kernels, and search policy are unchanged.
- Hosted CPU and installed-wheel checks are required for this Rust adapter boundary.

## 2026-11-22 - Run the panel-v2 identity tests in the CPU adapter gate

- The bridge's typed panel-v2 manifest and identity validator now live in a shared Rust module compiled with the CPU Torch feature; the CUDA C ABI bridge imports the same implementation.
- The hosted Rust gate selects the four named manifest tests from that CPU module and checks that each actually ran. This avoids the previous zero-test filter and avoids unrelated full-crate tests.
- The panel manifest source is included in native preparation, cache fingerprints, and routing classification.

## 2026-11-22 - Require panel-v2 Rust unit tests to execute

- Removed the over-specific Cargo test-name filter that returned success with zero tests (48 filtered out) on the pinned producer crate.
- The adapter gate now runs the library test suite and requires all four panel-v2 scorer manifest cases to appear in successful output before it can save the native build cache. A zero-test or missing-case run fails with a concise marker.
- Producer routing, cache keys, and inference-policy behavior are unchanged.

## 2026-11-22 - Keep installed CNOT dispatch diagnostics redacted

- The two-rank installed-wheel job keeps the complete diagnostic log in the runner's private temporary directory. On success it emits only three fixed PASS markers; on failure it emits only the fixed phase and exception type from the test's structured marker.
- This preserves the workflow's redacted-status contract while making the failing phase visible in public Actions output. It does not change dispatch behavior or test coverage.

## 2026-11-22 - Move the CNOT public-dispatch fingerprint into beam-runtime

- Added a typed Rust digest for the CNOT route request and exposed it through PyO3. The public Python entry uses this API inside the existing checked Gloo phase; older wheels retain the previous byte-for-byte Python fallback.
- Installed-wheel coverage compares the Rust and legacy digests across engine values, strict mode, and the u64 depth boundary, then exercises both the installed Rust API and the older-wheel fallback through public `search_cnot`.
- Search ordering and semantics, stage calls, scorer, CUDA kernels, and collective ordering are unchanged. Physical CUDA/NCCL execution remains a separate acceptance gate.

## 2026-11-22 - Accept the current panel-v2 producer revision

- Added producer source revision `eafc0f82f088603a525f428a8fa3d00e9e702fa8` to the consumer allowlist under the existing emitter ABI hash. Kept support for the prior `42ed72f587ab70fc74a85cf0a25001efb29cb994` and historical `7310b1eb5ec07c76c131ba8c60b105ff4aad7a9c` receipts.
- Updated the hosted no-Torch emitter fixture to load the actual producer serializer at `eafc0f82f088603a525f428a8fa3d00e9e702fa8`, create a receipt, and pass it through the consumer resolver. Added a regression for the previous source pin. The no-Torch fixture passed on commit `d3bb737777ba603a002099f1de95de6b85de9eb4` ([run 45029744326](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45029744326)); installed-wheel validation passed ([run 45029740790](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45029740790)). Physical GPU jobs were skipped; no paid run occurred.

## 2026-11-22 - Include the resolved inference plan in Rust session identity

- The installed-wheel identity test requires the schema-v3 native extension and passes its canonical JSON identity through the real PyO3 `SearchSession` API; the session test checks same-plan reuse and invalidation after plan or model changes.
- Extended typed permutation preparation identity with the resolved backend, policy and row limit from the Rust inference resolver. A repeated `NativeSession` call can reuse its resident rank owner only when the plan and other preparation inputs match; a changed plan invalidates preparation.
- Kept schema-v2 extension compatibility by carrying the plan inside its existing structured options object.
- The installed-wheel inference-policy check calls the actual installed Rust extension through `prepare_runtime` and verifies the runner selection and resulting profile.

## 2026-11-22 - Split panel-v2 producer feedback and build caches

- Hosted routing contracts inspect the actual venv-qualified handoff command and require preparation to precede Rust/PyTorch setup.

## 2026-11-22 - Coordinate compatibility-route CNOT identity setup

- Moved CNOT identity construction in the admitted Rust compatibility route into a rank-wide checked Gloo phase before transport startup. A rank-local allocation/initialization error now returns the same phase and cause on every rank.
- The installed-wheel Gloo test hides the newer controller ABI, injects the identity failure independently on rank 0 and rank 1, confirms transport does not start for the failed request, and retries a public search on the same process group.
- Search rules, packed state representation, scorer, CUDA kernels, precision, and collective transport are unchanged.

## 2026-11-22 - Resolve permutation device selection in beam-runtime

- Moved device-list policy from the Python backend into a typed Rust runtime function. The adapter supplies the visible CUDA count, explicit `devices` or `num_gpus`, and normalized CayleyPy/Torch graph-device observations.
- Preserved explicit selection, exact requested GPU counts, all-visible-GPU selection for absent/CPU graph devices, configured CUDA order, `cuda` mapping to ordinal zero, the 128-device limit, and existing rejection cases.
- Wheels without the new PyO3 function keep the Python policy. Runtime kernels, precision, scoring, graph search, and launch visibility mapping are unchanged.

## 2026-11-22 — Rust scheduler rank resolution

- The public torchrun/Slurm rank parser now uses the typed result from `beam-runtime` when the installed wheel provides it. The Python API and `ScheduledRank` dataclass remain unchanged; older wheels retain the existing Python parser.
- Rust validation errors are mapped back to the public `ValueError` contract. A supported Rust resolver failure cannot silently switch the rank assignment path.
- This transfers scheduler metadata only; it does not change device binding, rank launch selection, NCCL transport, or GPU execution.


## 2026-11-22 - Resolve public scheduler rank in beam-runtime

- Added a typed Rust/PyO3 resolver for torchrun and Slurm scheduler environments and routed the public Python `cluster.scheduler_rank` helper through it.
- Preserved the `ScheduledRank` API, malformed-input `ValueError`, and compatibility fallback for installed wheels without the resolver. Errors from a present Rust resolver do not silently switch rank assignment paths.
- Installed-wheel validation passed on `a96be795a011174d7f244c06f1593a62b16e6c27` ([run 45052314835](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45052314835)); Rust CPU/Gloo and hosted acceptance passed ([45052314834](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45052314834), [45052315268](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45052315268)). Physical CUDA/NCCL was skipped.


## 2026-11-22 - Resolve scheduled CUDA ordinal in Rust

- Added a typed `beam-runtime` rule for mapping the local scheduler rank into the visible CUDA namespace and exposed it through a separately versioned PyO3 API.
- Routed `ScheduledRank.cuda_ordinal` through the installed extension; kept the same Python method, exact validation behavior, and fallback when an older wheel lacks the function.
- Added Rust runtime contract tests and installed-wheel checks for a single visible device, local ordinal mapping, insufficient visibility, error propagation, and legacy fallback. No device binding or NCCL behavior changed.
- Rust CPU/Gloo passed in [run 45054019605](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45054019605), installed-wheel validation passed in [run 45054019597](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45054019597), and the hosted acceptance harness passed in [run 45054020205](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45054020205); the physical GPU job was skipped.


## 2026-11-22 - Resolve child CUDA visibility in beam-runtime

- Moved logical CUDA-index mapping through inherited `CUDA_VISIBLE_DEVICES` into a typed Rust runtime function and exposed it through the existing versioned device-binding PyO3 API.
- The public `child_environment` path now uses the installed resolver; it preserves input order, duplicate indices, token trimming, exact invalid-token errors, and compatibility fallback for older wheels.
- Added a hosted installed-wheel test through child environment construction and Rust runtime contract cases. Device selection, physical binding, CUDA kernels and NCCL setup are unchanged.
- Rust CPU/Gloo, installed-wheel, and hosted source acceptance passed on `db3e1be`: [45055128201](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45055128201), [45055128252](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45055128252), [45055128570](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45055128570). Physical CUDA/NCCL was skipped.


## 2026-11-22 - Build permutation worker child environment in Rust

- Moved reserved-variable filtering, selected CUDA visibility, CUDA device-order preservation and NCCL ID path insertion into a versioned `beam-runtime` operation.
- Routed the public permutation `backend.child_environment` through the installed PyO3 extension; retained the same output keys and Python fallback when the wheel lacks the operation.
- Added installed-wheel and Rust contract coverage for environment isolation, selected device order, inherited device identifiers, invalid mapping and older-wheel fallback. Search, kernels, precision and transport are unchanged.


## 2026-11-23 - Resolve permutation search phases in beam-runtime

- Added a versioned Rust phase plan for the existing permutation inference calibration, capacity discovery, maximum-frontier refinement, downstream calibration and working-capacity selection branches.
- The public runner consumes the Rust plan while preserving stage order, model/backend predicates, delayed capability errors and the existing Python implementations of each stage. Older wheels use the matching compatibility plan; errors from the installed Rust resolver fail explicitly.
- Added Rust plan contract cases and an installed-wheel check through the runner's phase-plan helper. Rust CPU tests passed in [run 45135569729](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45135569729); the installed-wheel policy step passed on source SHA `258cd9f3428edd2fb89212c92290ac59a520527a` in [run 45135335424](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45135335424). No physical CUDA/NCCL run was performed.


## 2026-11-23 — Rust-owned permutation execution width

- Added a versioned typed Rust execution plan that returns the existing ordered preparation phases and the initial calibration width for exact and max requests.
- The public permutation runner now uses that width before microbatch planning; maximum-frontier, capacity selection, models, kernels, multi-GPU behavior and numerical policy are unchanged. Old wheels keep their previous route.
- Added Rust width contract cases and an installed-wheel consumer check that observes the width passed by the runner. Rust CPU tests passed 3/3 in [run 45139333020](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45139333020); the installed PEP 517 wheel passed on source SHA 565694c013863238bb9ce38e403e35dfd1231221 in [run 45139332961](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45139332961). Physical CUDA/NCCL remains unverified.


## 2026-11-23 — Rust-owned permutation planning session

- Routed the public permutation \`NativePlanSession\` through the existing Rust \`PlanningSession\`; Python remains the adapter and keeps the older-wheel compatibility path.
- Added an installed-wheel CPU fixture with two synthetic ranks, repeated admission on stable Rust-owned PIDs, and parity with the Python fallback.
- The external wheel smoke step passed on source SHA \`7304818d0ab7860869053ef01dda5af71ad44ed1\` in [run 45142440137](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45142440137). Remaining shared CPU/Gloo steps were still in progress at the time of recording. Physical CUDA/NCCL remains unverified.


## 2026-11-23 — Exercise public permutation session reuse through the installed Rust owner

- Added an installed-wheel CPU fixture that runs the public `NativeSession.run` adapter with the real compiled PyO3 `SearchSession` and Rust-supervised synthetic rank processes at world sizes 1 and 2.
- Verified stable rank PIDs and increasing request count for a repeated identity, and fresh workers after inference-plan, model-artifact, and graph-geometry changes. Every returned path is replayed against the fixture graph.
- The fixture does not emulate CUDA kernels or NCCL; physical one- and two-GPU acceptance remains pending under the active pause.
The targeted installed-wheel session-identity step passed on code SHA `9148293de77c4e854193221633404dfbf44f0748` in [run 45151845921](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45151845921) (step 13). The separate public-owner CPU job passed on the same SHA in [run 45151845760](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45151845760). The session test uses synthetic CPU workers; no CUDA/NCCL behavior is claimed.

## 2026-11-23 - Verify installed CayleyPy graph method dispatch through Rust

- Added an installed-wheel CPU case for `enable_native()` followed by the public `CayleyGraph.beam_search()` method. It uses the compiled Rust `SearchSession`, Rust-supervised synthetic workers at world sizes one and two, and independent path replay.
- The first installed-wheel attempt exposed a fixture-only worker condition mismatch: the older reuse case lost its solved terminal, while the added graph method had a different generated root. Restored the older fixture and made the graph-method worker success explicit in its launch environment.
- On source SHA `bf79da8ed2f5504d09fbe91ca1b7a33142966780`, the installed-wheel step passed all 7 selected tests and the full installed-wheel job passed in [run 45161860862](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/45161860862). This uses synthetic CPU ranks; no physical CUDA/NCCL claim.