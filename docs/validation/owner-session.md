# One paid worker across revisions

The previous controller destroyed its own reservation after a single
observation. Revisions [52423376813](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52423376813),
[52426466786](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52426466786)
and [52431337327](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52431337327)
restaged the same 4,779,571,470-byte CUDA bundle. At the measured active
rate of $0.11916667/h the two release-to-request gaps of about 260 and
1196 s would have cost about $0.009 and $0.040 to bridge. Those are
counterfactual idle charges. They do not establish net savings.

## Operation

The [controller and inert template](https://github.com/TryDotAtwo/MultiGPUBeamSearch/tree/fab403aefe9f58d76c90927f6cf6ef88ee327fac/tools)
on the existing worker branch belong to a single Actions run. There is
no paid trigger on the project branch. Provision only within the
remaining project budget, with an explicit lease envelope including
the transfer allowance, cleanup and storage. Set the original workload
scope and compatible receipts at dispatch. Set continuation only while
there is planned work. The first observation uploads before the controller
waits. A separate watchdog checks the original contract clock and price.

Publish a new sequence in `.github/beam-session.json` on the controller
branch. This path does not retrigger provisioning. Each request names
the original run in `owner` and a strictly increasing `sequence`.
Wait for acknowledgement before replacing a request. Use one of

* `finish: true` to end the series
* `ready_not_before` with a Unix time for a dependency, optionally the
  exact resident `build_key` to credit its measured compile cost
* `environment` with the existing dependency digest, `source_sha` at
  the active preview or delivery tip, `work_seconds` covering the job,
  `args` as an array, and `continue` for another planned observation.

Only changed tracked sources go from Actions to the worker. A lock
protects the stable CMake path and the build cache. Each observation gets
separate history, logs and calibration files. A compatible native key
can reuse a binary. Changed native inputs still pass through the builder.
A new observation never extends the original budget or deadline.

## Decision

Use only already observed compatible intervals. Condition on elapsed
idle time. Group arrivals outside the affordable window with misses.
An incomplete interval cannot count as a miss beyond its observation.
Use the invariant Bernoulli Jeffreys predictive probability for a return
and the empirical conditional mean over arrival times. The idle cost
includes a whole waiting interval on no return. Reprice when an expected
arrival fails to materialize. Missing timing evidence leaves break-even
bounds. A ready job can use the worker directly.

Compare billed seconds and time separately. Among options that pay for
themselves in expected spend and fit even with no return, maximize
expected seconds saved over a cold acquisition. The cold clock includes
provisioning, transfers and installation. The first full source transfer
prices an unknown patch until measured. Common recompilation and warmup
cancel. Without a scoped disk quote and both measured restart outcomes,
retain only bounds for stopping. A failed restart costs queue time plus
a new cold acquisition in the forecast. This controller never opens a
replacement automatically. See [Vast pricing](https://docs.vast.ai/guides/instances/pricing)
and [restart restrictions](https://docs.vast.ai/guides/instances/manage-instances).

[Hosted checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52444637972)
exercise source updates, late and missing work, dispatch, restart and
cleanup with simulated provider calls. [Build keys](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52441094557)
were checked with the real source digest and a sentinel. No live restart
or physical cross-revision saving was measured by these checks.
