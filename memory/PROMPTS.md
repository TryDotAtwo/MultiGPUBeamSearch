2026-12-29: Иван просит, чтобы селектор сам оптимизировал K₁ (обратный BFS), K₂ (перебор Stream 2) совместно с шириной. Учитывать предподсчёт, VRAM, нагрузку Stream 2 и ожидаемое сокращение поиска. Сохранение скорости инференса — рекомендация, а не запрет на выгодный план.

2026-12-29: «А нахуя ты инстансы постоянно удаляешь? Это лишнее трата времени и денег на перекачки образов туда-сюда». Reuse provisioned workers, inputs and applicable builds across linked observations within the budget. The updated project rules require a Bayesian comparison of running, stopping with storage and releasing. Include compatible CI revisions, no demand, availability on restart, queues, transfer, build, warmup and one fixed spending and cleanup boundary.

2026-12-29: Ivan via project coordination requests Bayesian acquisition both in the development decisions and in the ordinary inference controller. Replace the fixed start and shuffled probes. Account for warmup, reuse, optional trials, full cost and remaining work.

2026-12-29: «Ну выгрузить что было на моём компе на гитхаб и hf - это можно конечно». One-time publication of existing project material is allowed.

2026-12-29: «Конечно можно мой комп использовать для cli и подообного. Главное на мой комп не качать и с него не качать никуда. А по ssh подрубаться и прочее - можно конечно». This supersedes the earlier restriction on CLI and SSH for remote control. All project files and compute remain remote.

2026-12-29: «Продолжай». «Вот цель грамотная. Примерно такую же сделай себе». «Я удалил цель - ставь новую, правильную». Ivan excluded the BFS-specific document and hardware matrix. Current beam-search objective:

Исправить дефекты из аудита MultiGPUBeamSearch и реализовать единый адаптивный селектор на штатном пути CayleyPy и нативного раннера от анализа графа и модели до исполнения на одной GPU, нескольких GPU и нескольких узлах. Минимизировать полное время до требуемого результата с учётом анализа, компиляции, калибровки, инференса, дедупликации, global top-K, обмена, памяти, истории, восстановления пути и вывода. Для фиксированного K соблюдать ширину. Для max тем же алгоритмом быстро находить большую эффективную ширину с сохранением полезной параллельности.
1. Общность с выбора идеи. Исключить прямую и скрытую подгонку в генерации, отсеве, приоритетах, кэше и исполнении. Сохранять семантику оценки, точный отбор уникальных кандидатов, порядок ничьих, родителей, пути, replay и общий резервный путь. Различать точность шага лучевого поиска и гарантию оптимальности решения.
2. Автоматически исследовать операции, структуру, симметрии, базисы и допустимые представления. Совместно выбирать алгоритм, хранение и раскладку от инструкций АЛУ и регистров до варпов, блоков, GPU и узлов по свойствам входа, модели, устройств, живой памяти и топологии.
3. При неопределённости применять байесовское принятие решений с начала анализа, включая выбор экспериментов, полную цену и ожидаемый остаток работы, обновление по измерениям и обоснованную остановку. Не выдумывать вероятности. Приоритет крупным улучшениям.
4. Обосновать каждый порог, вес, априорное распределение, ограничение и остановку математикой, контрактом, ресурсами или применимыми измерениями. Отделить прогноз от доказательства. Проверять практический выбор по полному времени, точности, участию устройств, памяти и трафику в пределах нужных для решения проверок. Переиспользовать результаты, минимум новых проверок. Только GitHub, HF и Vast, без ноутбука. До $30 суммарно с прежними расходами. Не плодить ветки.

2026-12-28: «Продолжай». Resume the paused implementation and missing physical check from the saved code, preserving the same remote-only scope and remaining budget.

2026-12-27: Ivan requested removal of the unsupported 512 MiB additive Torch allowance, 768 MiB native allowance, 1.25 shard multiplier and 64-shard refresh period from ordinary planning. Preserve safe exhaustion behavior. Distinguish the runner's total blend minimum from an additive charge. Reuse existing evidence and test consequential changes only.

2026-12-27: «Субагентов применяй чтобы помогали тебе». Use scoped contributions and integrate them in the project branch. Preserve remote execution and the original budget.

2026-12-27: Ivan asked why development stopped at the audit. Continue the active algorithm work. Address the open proposal and selection limits on the general path, retaining the remote-only workflow, measured cost of information, and existing total budget.

2026-12-27: Иван возобновил работу после остановки эксперимента. Продолжить от обработки нехватки памяти при подборе батча. Сохраняются требования к обычному выбору ширины, экономике измерений, общему лимиту в $30 и работе через GitHub и Hugging Face. Прерванный запуск не даёт измерения скорости.

2026-12-26: Ivan clarified that max means choosing the largest frontier the ordinary search can handle quickly and efficiently. Preserve useful parallelism when selecting width. Natural increases in global top-K work are acceptable. After resolving the integer, run the same scheduling and execution path used for explicit K.

2026-12-26: Ivan reiterated that the program must adapt on unfamiliar graphs, operations, GPU cohorts, topology, memory and workloads. Derive candidate limits from semantics, resources or evidence. Use previous results before a new experiment, include discovery, compilation and rental in decisions, and skip marginal tuning.

2026-12-26: Ivan requested a one-time review of the complete active stack, including choices before measurements. Trace which alternatives are excluded by graph, model, topology and machine assumptions. Separate resource and semantic constraints from heuristics. Optimize complete time including discovery. The existing budget may also cover other GPU types when that would distinguish a portability hypothesis. No test grid or mandatory repeats.

2026-12-26: Ivan asked where the 80% throughput rule originated and what purpose it serves. Trace the original change and judge it against the maximum-width objective. Keep a numeric width unchanged.

2026-12-26: Ivan requests useful work in parallel during active computations, including independent tests on several hosts. Use the existing combined $30 ceiling for dual RTX 3060 hosts. Keep all jobs remote, address different questions, and release each host as soon as its work finishes.

2026-12-26: Ivan questioned whether retaining 80% throughput is an appropriate width criterion. Evaluate the objective and observed evidence without assuming a new threshold or silently changing the working-width contract.

2026-12-26: Ivan resumed development after the first direct GitHub to Hugging Face publication. Continue the general selector work within the existing dual RTX 3060 campaign. Keep execution remote and the separate training work paused.

2026-12-26: Ivan authorized using the signed-in laptop and Codex to configure project publishing autonomously. Keep measurements and computation remote. Preserve the current spending limits.

2026-12-26: Apply the same decision method when the problem, device or desired outcome changes. Derive choices from the contract, measured resources, expected remaining work and the full cost of information. Do not tune rules for a target example.

2026-12-26: Ivan authorized attempting the one-time login on HF Jobs without a linked card. No card attachment, account top-up or subscription. Retain the GitHub to HF publication path if Jobs is unavailable.

2026-12-26: Ivan authorized provisioning the credentials needed to write this project's public results under my control. Provision access directly without having Ivan create or transmit API keys. Retain remote-only operation and the existing budget boundaries.

2026-12-26: Price optional component acquisition before admission and measurement on the ordinary Python path. Remove proposal-name preferences, the service ratio cutoff and fixed shortlists. Preserve the ABI, frontier and user budget. Use hosted CPU checks without additional rentals.

2026-12-26: Ivan requires expected remaining work in Bayesian decisions, an explicit basis for thresholds and priors, and specialization on the current workload. Apply that to the ordinary beam selector and distinguish memory evidence from timing decisions.

2026-12-26: Ivan requires public GitHub and Hugging Face repositories for this project. Migrate and verify existing work first. Use only remote services with no operations or transfers through his computer. Preserve confidential and third-party material outside public repositories.

2026-12-26: Ivan authorized parallel development and testing of substantial pipeline improvements on dual RTX 3060 Vast hosts. Total cap for this task is USD 30 across all hosts.

2026-12-26: Ivan requested an independent project and beam plugin audit using the current GPU Engineering approach, from ALU registers through multi-GPU exchanges, and a Bayesian execution selector adapted from BFS.

2026-11-19: Ivan authorized installing the repository Actions secret `VAST_API_KEY`. The current hosted Actions environment has already authenticated with this secret; the existing value must not be exposed in code, command arguments, or logs.

2026-11-19: Ivan asked to continue the Rust + CUDA/C++ rewrite, including CNOT, without optimization; preserve multi-GPU architecture and Python compatibility, and synchronize verified changes with GitHub.

2026-10-10 user requirement: Update existing public Kaggle notebook and leave only one GitHub branch in MultiGPUBeamSearch. Preserve checked source and historical reproducibility evidence. No additional GPU rentals.

## 2026-10-10 GNN requirements
Implement our own support for the two-level GNN architecture in issue #5, without using the submitted implementation as runtime. Provide both LibTorch and CUTLASS backends and preserve the five-stream search architecture.


GNN acceptance rental authorized: up to $5 total including disk/traffic. Implement our own GNN from issue5 with both LibTorch and CUTLASS; preserve beam architecture and do not use subagents.


2026-10-10: User requested running a large GNN comparison after the tiny fixture; approved a new RTX3060 rental up to $5 total. Compare matched Python/PyTorch, native LibTorch and native CUTLASS inference, archive results via GitHub and remove own rental.


## 2026-10-10: native GNN CUTLASS fusion
Requirement: improve large GNN native CUTLASS by at least 2x, preserving beam architecture and numerical correctness; profiling rental authorized up to $5.


## 2026-10-10: GNN fused rounded bias
User requested separate bias removal, RTX3060 speed/precision verification, an active goal and authorized $5 total for new tests.


## 2026-10-10: further GNN optimization with Astra
Continue improving GNN while measured gains remain, consult Astra as expert, preserve architecture; new GPU-test budget $10 total.

2026-10-11: Fix slow results publication and misleading published status. Keep the checked Cube555 solver and GitHub-only inputs; no new GPU execution.

2026-10-25: User authorized publishing the verified Cube555/API/autotuner changes to GitHub and updating the existing public Kaggle notebook. Use GitHub-pinned source and inputs; preserve requested beam and explicit blend.

2026-10-27: Run two Cube555 Kaggle searches at beam 2,500,000 on 2×T4 using the reference blend notebook settings: a legal scramble around 10–12 moves and a puzzle around 100 moves. Do not silently reduce requested beam. For unstable component-calibration baseline timings, permit one bounded retry and report failure explicitly if still unstable.

2026-10-31: Ivan asked whether the Cube555 helper can be omitted so the notebook is “through CayleyPy” rather than exposing unfamiliar MultiGPUBeamSearch modules. Keep graph search on CayleyPy's graph.beam_search API; puzzle/model loading and result handling may be optional convenience helpers, while native multi-GPU activation/session still requires the current adapter. Do not claim the public interface is CayleyPy-only until CayleyPy or its official optional backend exposes that native integration.


2026-10-31 clarification: Keep `import multigpubeamsearch`. Remove only the puzzle-specific `multigpubeamsearch.cube555` helper; configure other problems with a CayleyPy graph, supported predictor/model, and start state, then use the common beam-search API.


2026-10-31 clarification: Keep `import multigpubeamsearch`. Make the public notebook specifically for Cube555, with a straight-line graph/model flow and no generic input branches or repeated guard code. Retain the useful first-cell puzzle, model/blend, beam, collect, BFS, reflection, GPU and publication settings. Save a Kaggle Quick Save without running the search.

2026-11-06: Ivan requested completion and closure of GNN issue #5. Compare both Level-1 encoders and the existing baseline under matched training and evaluation conditions. Separately assess the architecture required for CNOT issue #6.


2026-11-06: Ivan asked to implement what is feasible for issue #6 and ensure the code works with more than eight GPUs, including GPUs distributed across multiple nodes.

## 2026-11-07 — approved Rust/CUDA refactor
User requested implementation of the accepted unified-main + Rust/CUDA/C++ plan in docs/plans/2026-11-07-rust-cuda-runtime.md. Preserve existing specialized inference, public Python adapters, all supported GPU families and algorithmic semantics. Total paid-compute budget USD 50. Follow-up: builds and tests on Vast, all local artifacts on D. Follow-up: publish necessary source to GitHub and keep the local checkout synchronized with the latest main.


2026-11-07 resource correction: Ivan questioned the 2xRTX3090 choice and preferred cheaper RTX3060 instances. Use the cheapest adequate remote GPU configuration, keep the USD50 total cap, and retain the earlier instruction to publish verified source and synchronize local main.

2026-11-16: «Продолжай переписывание на раст. Пока просто переписываем. Ничего не улучшаем». Continue the Rust migration while preserving existing algorithms, CUDA kernels, numerical behavior, interfaces and multi-GPU semantics; defer performance optimizations and benchmarking.

2026-11-16 follow-up: Fully transfer beam search, including CNOT, to Rust and
CUDA/C++, while preserving the multi-GPU architecture and Python/Kaggle
compatibility. Publish verified changes to GitHub and synchronize local main.
Keep an active goal until the migration and required verification are complete.

2026-11-16: Ivan requested completing the Rust + CUDA/C++ migration, including CNOT, without optimizations or changes to multi-GPU architecture and compatibility. Retain Python bindings for Kaggle and other environments.

2026-11-17 remote-only execution: Ivan instructed that Windows may retain repository code only. Do not download datasets, weights, checkpoints, logs, results, archives or build outputs. Use GitHub-hosted Actions and the already-owned Vast instance; check current status and never start, stop or rent it. No local SSH/SCP; keep raw logs on Vast and expose only sanitized Actions reports. Ivan explicitly approved storing the existing Vast API key as the repository Actions secret.


2026-11-17 follow-up: Windows may contain repository source and small source-controlled instructions only. Run builds and checks remotely through GitHub Actions and the already-owned Vast instance. Do not create local datasets, weights, checkpoints, logs, result archives, dependencies, binaries or build outputs; preserve full logs/results remotely in test_results/ and Actions artifacts, leaving only small verification notes in the checkout. Check instance status before access; do not start, stop or rent compute without a user-set budget. Keep Python compatibility and the multi-GPU architecture; continue Rust + CUDA/C++ migration without optimization.

2026-11-18 follow-up: Ivan confirmed use of the existing `VAST_API_KEY` as the GitHub Actions repository secret. A working status workflow already verifies that the secret is available; do not print or copy its value into source or logs.
2026-11-18: Ivan reaffirmed the full Rust + CUDA/C++ migration including CNOT, with no new optimizations; preserve multi-GPU and Python/notebook/CLI/torchrun/Slurm compatibility, publish to GitHub main and synchronize the local checkout. Replacement AGENTS instructions require source-only local work, hosted GitHub Actions for builds/tests, logs and test artifacts in remote `test_results/` and Actions artifacts, and spending only within the user-set budget.

2026-11-19: Иван попросил продолжать полный перенос beam search на Rust + CUDA/C++, включая CNOT, с сохранением multi-GPU и публичной Python-совместимости; пока переносим существующее поведение без оптимизаций.

2026-11-19: Иван подтвердил запись уже имеющегося Vast API key в зашифрованный GitHub Actions secret `VAST_API_KEY`. Секрет передан через stdin; его значение не добавлялось в исходники и логи. Это разрешение не запускает оплачиваемые GPU-инстансы.

2026-11-20: Иван ответил «Я разрешаю» на запрос об использовании существующего Vast API key в зашифрованном GitHub Actions secret VAST_API_KEY; значение не раскрывать.


2026-11-20: Ivan сформулировал цель довести MultiGPUBeamSearch до проверенного запуска permutation и CNOT на Rust + CUDA/C++ со штатным checkpoint scorer. Сохранять мульти-GPU, Python, CLI, Kaggle, torchrun и Slurm, алгоритмы и precision. Исправлять публичные API и сбои распределённого запуска/обмена/отмены регрессионными тестами; сначала CNOT, где ранги могут выбрать разные коллективы. Проверить установленный wheel и физические 1/2 GPU, публиковать проверенные изменения в GitHub. Оптимизации не входят; соблюдать действующие ограничения ресурсов и бюджета.
