# MultiGPUBeamSearch owner exchange measurements

Source and experimental scope are described in the [validation note](../../docs/validation/stable-owner-exchange.md).
The [RTX 3060 trial](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51940653963)
used the [SM86 binary](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51940136065)
built from 050e7662cb378138757eb9bf840f1344ee9e053f. The binary artifact was
created before a separate runner compile probe failed due to an omitted compiler
definition. The [corrected compile check](https://github.com/TryDotAtwo/MultiGPUBeamSearch/actions/runs/51940501178)
passed. The dataset records the owner-partition test only. No third-party
models, input states, machine identifiers or private access details are included.
