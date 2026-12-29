# AGENTS.md — khai_deploy (GitHub NVIDIA-TAO/tao-deploy)

## Repository responsibility

Own the deploy part of the CV model gear's ops: the `khai.stacks` ops plug-in `khai_deploy.ops` (the
deploy stack's compile methods and anything else that runs in the deploy container). The deployment
steps are khai's (tao-khai `khai/skills/model-gear/compile/`, `khai/skills/model-gear/measure/`); change them there.
This folder is both
the project root (the `khai-deploy` distribution) and the import package `khai_deploy`; TAO's code
and root files elsewhere in the repository are untouched and nothing here imports `nvidia_tao_*`.
Shared contracts live in tao-core's `khai.core.cv`; the runner framework in `khai.harness.cv`; the
operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `ops/` | the `khai.stacks` "deploy" plug-in: the compile, measure, run_engine, build_plugin, profile_engine and profile_kernels methods, runs in the deploy container |
| `ops/commands/` | the ops `khai-op` also offers as commands (`build_plugin`, `compile`, `run_engine`, `measure`, `profile_engine`, `profile_kernels`): the Job's method, for a caller without a Job; `base.py` is what they share |
| `ops/cuda/` | the CUDA layer through pycuda: `context.py` (the device's primary context, pushed and popped); `graph.py` (work captured as a CUDA graph, through the driver library); `nvcc.py` (source files into a shared library) |
| `ops/trt/` | the TensorRT layer: `runtime.py` (TensorRT loaded lazily, the process's logger into the Job's log) |
| `ops/nsys.py` | Nsight Systems: a program traced, and the GPU time of each engine layer read from the trace |
| `ops/ncu.py` | Nsight Compute: a program's kernels measured, and the counters of each launch read from the report |
| `ops/profiled_engine.py` | one engine run under a profiler, in a process of its own: what both profiling ops share |
| `ops/process.py` | a program run to a time limit, stopped with everything it started (nvcc, nsys, ncu) |
| `ops/gpu_state.py` | the clocks and power mode a measurement is taken at (a Jetson's sysfs, else NVML) |
| `skills/khai-model-gear-deploy/` | the gear's SKILL.md and `references/ops.yaml`, shipped as package data |
| `tests/` | `ops/` suites, `gear/test_ops_yaml.py` (ops.yaml against khai's step cards) and the cross-gear import check |
| `docker/` | the deploy container image (TensorRT base) |

## Import rules

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_deploy.ops` | the deploy container | `khai.core.cv`, `khai.op` | `khai.harness` (the gear rules), `khai_data_services`, `khai_pytorch` | `khai-deploy[ops]` | `khai.stacks` "deploy" |

- No file imports TAO's own packages or names them in a string: the deploy code is its own, written
  from TensorRT's and pycuda's documentation (`tests/test_import_rules.py`).
- `ops` never imports PyTorch (the deploy image has none). TensorRT and pycuda reach `ops` only through
  `khai.core.cv.loading` inside the methods, never an import statement (khai's gear tests keep them out
  of the deployment steps).
- CUDA runs in `ops.cuda.context.cuda_context`: the device's primary context (TensorRT's too), pushed for
  the block and popped however it ends. Never `pycuda.autoinit`.
- Only TensorRT API that 10.3 (Jetson, L4T) has; newer API behind `hasattr`. Python 3.10 syntax.
- An op decides nothing from its own defaults: every decision value arrives in the Job. A command
  (`ops/commands/`) has no host, so it resolves the values as the host does (`--values`, else khai's shipped
  defaults) and hands them to the same method.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds.
- Keep imports free of I/O and optional GPU initialization.

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` editable from the `tao-core` submodule `$(TAO_CORE)` (default
`../tao-core`, its `khai/` folder is the `khai` project) plus this project editable; `make test`
runs pytest; `make lint` runs lint-imports; `make wheels` builds the wheels in place, from the checkout
(with uv, or `python3.12` and pip when uv is missing); `make image` builds the container from the `dist/`
wheels and fails unless every module imports in it (`make image-check` checks an image alone; needs Docker).

On the deploy base image (`BASE_IMAGE`, default `nvcr.io/nvidia/tensorrt:26.03-py3`): `make image-dev` makes
`.venv-image` once (the base's Python and TensorRT, editable `khai[op]` and this project, pycuda built by
the base's nvcc); `make image-test` runs pytest there, the `gpu` tests included; `make image-shell` opens
a shell. `GPUS` (default `--gpus all`, which needs Docker's nvidia runtime) can be
`--device nvidia.com/gpu=all` where only CDI is set up. On a Jetson, `--gpus` fails unless the nvidia
runtime is named: `GPUS='--runtime nvidia --gpus all'`. The arm64 (Jetson Thor) build is in `README.md`.

## Licences

- Every `.py` and `.sh` file starts with the SPDX header (`# SPDX-FileCopyrightText: Copyright (c) <year> NVIDIA CORPORATION & AFFILIATES. All rights reserved.` and `# SPDX-License-Identifier: Apache-2.0`), after any shebang. Files with their own third-party or full-text licence header keep it.
- Add a third-party dependency only if it is under Apache-2.0, MIT or BSD; ask before adding one under any other licence.
