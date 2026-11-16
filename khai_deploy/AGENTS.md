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
| `ops/cuda/` | the CUDA layer through pycuda: `context.py` (the device's primary context, pushed and popped) |
| `ops/trt/` | the TensorRT layer: `runtime.py` (TensorRT loaded lazily, the process's logger into the Job's log) |
| `skills/khai-model-gear-deploy/` | the gear's SKILL.md and `references/ops.yaml`, shipped as package data |
| `tests/` | `gear/`, `ops/` suites and the cross-gear import check |
| `docker/` | the deploy container image (TensorRT base) |

## Import rules

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_deploy.gear` | the agent host | `khai.core.cv`, `khai.harness.cv.documents`, `khai.harness.cv.errors`, `khai.harness.cv.runner.engine` (and `.components`), `khai.harness.cv.registries.packaged`, `khai.harness.cv.runner.gears.common` | `ops`, `khai.op`, other gear packages, NumPy, PyTorch, PIL, SciPy, cv2 | `khai-deploy[gear]` | `khai.gears` "model_gear_deploy" |
| `khai_deploy.ops` | the deploy container | `khai.core.cv`, `khai.op` | `gear`, `khai.harness`, `khai_data_services`, `khai_pytorch` | `khai-deploy[ops]` | `khai.stacks` "deploy" |

- No file imports TAO's own packages or names them in a string: the deploy code is its own, written
  from TensorRT's and pycuda's documentation (`tests/test_import_rules.py`).
- `ops` never imports PyTorch (the deploy image has none). TensorRT and pycuda reach `ops` only through
  `khai.core.cv.loading` inside the methods, never an import statement; `gear` never names them.
- CUDA runs in `ops.cuda.context.cuda_context`: the device's primary context (TensorRT's too), pushed for
  the block and popped however it ends. Never `pycuda.autoinit`.
- Only TensorRT API that 10.3 (Jetson, L4T) has; newer API behind `hasattr`. Python 3.10 syntax.
- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- Keep imports free of I/O and optional GPU initialization.

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` editable from the `tao-core` submodule `$(TAO_CORE)` (default
`../tao-core`, its `khai/` folder is the `khai` project) plus this project editable; `make test`
runs pytest; `make lint` runs lint-imports; `make image` builds the container from the `dist/`
wheels (needs Docker).

On the deploy base image (`BASE_IMAGE`, default `nvcr.io/nvidia/tensorrt:26.03-py3`): `make image-dev` makes
`.venv-image` once (the base's Python and TensorRT, editable `khai[op]` and this project, pycuda built by
the base's nvcc); `make image-test` runs pytest there, the `gpu` tests included; `make image-shell` opens
a shell. `GPUS` (default `--gpus all`, which needs Docker's nvidia runtime) can be
`--device nvidia.com/gpu=all` where only CDI is set up.
