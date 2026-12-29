# One paid worker across revisions

[The first physical series](../../test_results/owner-reuse-20261229/README.md)
used one activation for three project revisions. The additional deltas
were 53,517 and 28,050 bytes. The second reused the release binary and
the third built the changed kernels. Provider cleanup was verified
after the final observation.

[Five observations on one worker](../../test_results/owner-frontier-20261229/README.md)
included a further request that arrived after the previous search.
Two observations reused one compiled binary. The fourth failed after
replay because a test launcher sent CMake to an activation's copy of
the binaries. The [hosted reproducer](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52459291534)
binds the test targets to the sidecar's build key. Only the directory
under `cache_dir/builds/<build_key>` holds the CMake project. Neither an
activation's bin directory nor the first available CMake tree identifies it.

The previous controller destroyed its own reservation after a single
observation. Revisions [52423376813](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52423376813),
[52426466786](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52426466786)
and [52431337327](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52431337327)
restaged the same 4,779,571,470-byte CUDA bundle. At the measured active
rate of $0.11916667/h the two release-to-request gaps of about 260 and
1196 s would have cost about $0.009 and $0.040 to bridge. Those are
counterfactual idle charges. They do not establish net savings.

[The subsequent solution checks](../../test_results/owner-solutions-20261229/README.md)
used a single new activation for four tasks. Both auxiliary CUDA targets
passed. Runner preparation after the first build took 1.19 to 1.27 s,
including a new Python revision with a 44,588-byte source delta. The
original workflow retained responsibility for teardown and the bill.

[The next six tasks](../../test_results/owner-ordinal-20261229/README.md)
needed a single provision, a 103,077-byte delta and two native builds.
Four binary reuses cost under two seconds each. The controller retained
the worker across three idle decisions and then released it when none
of the forecast holding periods had positive joint value. Observed
billing for the full series was $0.084.

## Operation

The [controller and inert template](https://github.com/TryDotAtwo/MultiGPUBeamSearch/tree/fab403aefe9f58d76c90927f6cf6ef88ee327fac/tools)
on the existing worker branch belong to a single Actions run. There is
no paid trigger on the project branch. Provision only within the
remaining project budget, with an explicit lease envelope including
the transfer allowance, cleanup and storage. Set the original workload
scope and compatible receipts at dispatch. Set continuation only while
there is planned work. The first observation uploads before the controller
waits. A separate watchdog checks the original contract clock and price.
The [paired-storage workflow](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/f9a1417dad648058d02771898be0e51499d31993/.github/workflows/test-owners-reference.yml)
shows how the [controller](https://github.com/TryDotAtwo/MultiGPUBeamSearch/blob/f9a1417dad648058d02771898be0e51499d31993/tools/owner_vast.py)
was used for a specific series. The authorization, spend, artifacts
and lease deadline in that historical run belong only to that series.

Publish a new sequence in `.github/beam-session.json` on the controller
branch. This path does not retrigger provisioning. Each request names
the original run in `owner` and a strictly increasing `sequence`.
A single packet replaces all remaining work. When several jobs are ready
during a build, put them in an ordered `requests` array under the single
`owner`. Give each job its own increasing sequence and set `continue` on
all nonterminal jobs. The controller consumes the first unseen entry and
checks that it still fits the same lease. Use a single packet for a stop or
a dependency forecast. Supported messages include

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

Only earlier, compatible observations enter the decision. An immediate
request at the first poll reuses the worker directly. Mark it as ready
so that time spent reading a queue which was already populated will not
serve as a sample of waiting after an empty poll. Historical gaps without
this annotation keep their original interpretation. At each possible
return time t count arrivals by t and misses observed through t. A shorter
observation is censored. Later work can close the last open interval once
its starting time is known. A deliberately finished series supplies no
invented return. A known build or CI dependency can postpone the earliest
possible arrival. Silence during that delay is uninformative.

The predictive probability of a return by t is (arrivals + 1/2) divided
by (arrivals + misses + 1), using the Bernoulli Jeffreys prior. Integrate
the remaining probability of waiting between successive observed times
to price idle rent, including a full wait if nothing arrives. Reconsider
when the earliest forecast fails. On a miss at elapsed time e, the
remaining chance through e + t is (F(e+t) − F(e)) / (1 − F(e)). Apply
the prior to the original history only. A dependency moves probability
mass to its completion and charges for the entire delay. If there is no
timing evidence, report
break-even bounds. A ready job can use the worker directly.

Average provisioning for the same environment and workload separately
from compilation conditional on an exact available build key. A linked
rebuild contributes one compile time and no new machine startup. Account
for the source archive and dependency bundle on the cold path and charge
the patch on reuse. [The controller tests](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52450034998)
cover these decisions with an injected clock.

Compare billed seconds and time separately. Among options that pay for
themselves in expected spend and fit even with no return, maximize
expected seconds saved over a cold acquisition. Work backwards through possible arrivals. On a miss, include only a
continuation that would actually be selected at that review. For example,
a 100-second advantage over starting cold and two past gaps of 10 and 80
seconds give F(10) = 1/2 and F(80) = 5/6. At the same active tariff the
remaining 70 seconds cost more than 100 × 2/3 after the first miss.
A new prior at that point would have wrongly increased 2/3 to 3/4.
Each comparison row describes a fixed holding period. The selected
forecast includes the conditional reviews and can switch from running
to stopped. It charges the first and second tariffs over disjoint times.

The cold clock includes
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

## CMake and the controller

[This check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52456786946)
compares the public archive with the checkout using both the complete
source digest and the declared CMake input digest. The release still
requires the matching C++/CUDA/Rust source bundle. The project's CMake
targets declare that they do not consume Rust or Cargo. Their compiled
artifact key includes ABI headers even inside the Rust tree. Foreign
and older trees without the declaration retain the full key. The
compiler, shape, build settings, source paths, libraries and actual
binary digests still have to match.

The on-disk shared library record for this scope binds the compiled
inputs. The runtime check also binds the full current source bundle and
the installed worker. Reuse of an ABI inspection requires the same
specification and the same library bytes. In the hosted test a different
controller reused the library, an incompatible layout failed and a new
ABI header disqualified the old artifact. The test used stand-ins for
the compiler and worker and supplies no GPU timing. Moving between
different absolute source directories can still require a rebuild.

## Connected work and cost limits

[Virtual-clock admission checks](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/52460564203)
exercise the controller with provider calls replaced. The initial
deadline covers connection, source staging, work and teardown. The
money limit additionally covers output and input fees and preserves the
original quote contingency. A transfer tariff can reduce affordable time
only when money is binding. A connection requires positive time even
before there is a timing sample. The controller records a measured
connection separately from transfer and a restart queue.

These changes follow [the five-job series](../../test_results/owner-frontier-20261229/README.md).
Its recorded reviews used the previous policy. No physical stopped-disk
experiment was necessary to exercise the decision boundary.
