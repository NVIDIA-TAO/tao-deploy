# AGENTS.md — khai_deploy (GitLab khai/tao-deploy)

## Repository responsibility

Own the deploy part of the CV model gear: the `khai.gears` package `khai_deploy.gear` (the
deployment steps of the model gear) and the `khai.stacks` ops plug-in `khai_deploy.ops` (the deploy
stack's compile methods and anything else that runs in the deploy container). This folder is both
the project root (the `khai-deploy` distribution) and the import package `khai_deploy`; TAO's code
and root files elsewhere in the repository are untouched and nothing here imports `nvidia_tao_*`.
Shared contracts live in tao-core's `khai.core.cv`; the runner framework in `khai.harness.cv`; the
operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `gear/` | the `khai.gears` "model_gear_deploy" package: deployment step builders, runs on the agent host |
| `ops/` | the `khai.stacks` "deploy" plug-in: the compile methods, runs in the deploy container |
| `skills/khai-model-gear-deploy/` | the gear's SKILL.md and `references/ops.yaml`, shipped as package data |
| `tests/` | `gear/`, `ops/` suites and the cross-gear import check |
| `docker/` | the deploy container image (TensorRT base) |

## Import rules

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_deploy.gear` | the agent host | `khai.core.cv`, `khai.harness.cv.documents`, `khai.harness.cv.errors`, `khai.harness.cv.runner.engine` (and `.components`), `khai.harness.cv.registries.packaged`, `khai.harness.cv.runner.gears.common` | `ops`, `khai.op`, other gear packages, NumPy, PyTorch, PIL, SciPy, cv2 | `khai-deploy[gear]` | `khai.gears` "model_gear_deploy" |
| `khai_deploy.ops` | the deploy container | `khai.core.cv`, `khai.op` | `gear`, `khai.harness`, `khai_data_services`, `khai_pytorch` | `khai-deploy[ops]` | `khai.stacks` "deploy" |

- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- Keep imports free of I/O and optional GPU initialization.

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` editable from the sibling tao-khai checkout `$(TAO_CORE)` (default
`../../tao-khai`, its `khai/` folder is the `khai` project) plus this project editable; `make test`
runs pytest; `make lint` runs lint-imports; `make image` builds the container from the `dist/`
wheels (needs Docker).
