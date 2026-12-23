# AGENTS.md — khai_deploy (GitLab khai/tao-deploy)

## Repository responsibility

Own the deploy part of the CV model gear's ops: the `khai.stacks` ops plug-in `khai_deploy.ops` (the
deploy stack's compile methods and anything else that runs in the deploy container). The deployment
steps are declared here (`gear/steps.yaml`); tao-khai carries no rule of a gear.
This folder is both
the project root (the `khai-deploy` distribution) and the import package `khai_deploy`; TAO's code
and root files elsewhere in the repository are untouched and nothing here imports `nvidia_tao_*`.
Shared contracts live in tao-khai's `khai.core.cv`; the runner framework in `khai.harness.cv`; the
operation runtime in `khai.op`.

## The folder's parts

| path | what |
|---|---|
| `ops/` | the `khai.stacks` "deploy" plug-in: the compile methods, runs in the deploy container; `modules.py`: the name of the stack's module (`compile`), which its methods' base class declares and tao-khai does not list |
| `gear/` | the declarations of the model gear's second image: `steps.yaml` (`check_deployment`, `measure_students`, `student_eval`, `engine_eval`, `compile`; each `gear: model_gear`), generated `components.yaml` and `metrics.yaml` (the system metric definitions `measure.trt_latency` reports — `latency_ms`, `latency_p95_ms`, `throughput_per_s`, `memory_mb`, `engine_mb`; published under `capabilities.metrics`, which a `gear.yaml` `metrics:` list serves for a gear home). Deploy owns `student.compile` and `student.check-deployment` (compiled engines, never checkpoints) and `student.engine-eval` (the `engine_eval` infer Job). `student_eval` calls the model image's `student.evaluate` through its layout; `engine_eval` asks for scoring by capability (`{capability: evaluate_predictions, of: task}` — the engine-owned component every image runs, never a named image). No `gear.yaml`, workflow or decision: the home image answers that layout |
| `contracts.py` | compiler and engine-measurement contracts and the deploy worker's hardware profile (`HardwareProfile`, published as `khai.cv.hardware-profile.v1`); `engine.py` owns engine metadata and its parser. The export result and `DeploymentCheck` stay shared: deploy's real latency method writes the check and model decisions read it; `EngineEvaluateRequest`/`EngineEvaluation` are the engine accuracy Job's contract |
| `ops/methods/measure/` | `measure.trt_latency` (the deployment check's GPU timings) and `measure.trt_accuracy`: run the engines of a `compiled` over a dataset role's images — staged without their annotations (the host's `unlabeled_dataset` strip; sealed benchmark labels reach only `evaluate_predictions`) — with the export's `preprocess` and `postprocess` (numpy, `khai.op`), writing `khai/predictions@1` via the task codec's `serialize`. An export whose graphs carry no `postprocess` is `postprocess_missing`; a graph with a non-image input is `not_implemented` (the deploy image tokenizes nothing). Tests fake `EngineRunner`/`cuda_context` — no GPU |
| `ops/methods/compile/` | `compile.tensorrt`: `plan.py` (what a request builds, pure), `tensorrt.py` (the Job), `metadata.py` (`engine.json`), `params.py` |
| `ops/cuda/` | the CUDA layer through pycuda: `context.py` (the device's primary context, pushed and popped), `hardware.py` (the worker's hardware profile) |
| `ops/trt/` | the TensorRT layer: `runtime.py` (TensorRT loaded lazily, the process's logger into the Job's log), `trtexec.py` (the engine build: a pure command, a runner that honours cancel and deadline), `engine.py` (loading a built engine) |
| `.agents/skills/khai-model-gear-deploy/` | the gear's SKILL.md and `references/ops.yaml` (agent-facing, not packaged) |
| `tests/` | `ops/` suites, `gear/` (the declarations, and ops.yaml against them) and the cross-gear import check |
| `docker/` | the deploy container image (TensorRT base) |

## Import rules

`scripts/make_components.py` also generates `gear/schemas.yaml`: this image publishes
`engine-metadata.v1` from `engine.EngineMetadata` and `hardware-profile.v1` from
`contracts.HardwareProfile` with their public IDs and schema bodies.
The host exports them from describe data, without importing a deploy package.

| package | runs where | may import | must not import | installed by | found through |
|---|---|---|---|---|---|
| `khai_deploy.ops` | the deploy container | `khai.core.cv`, `khai.op`, `khai_deploy.contracts` | `khai.harness` (the gear rules), `khai_data_services`, `khai_pytorch` | `khai-deploy[ops]` | `khai.stacks` "deploy" |

- No file imports TAO's own packages or names them in a string: the deploy code is its own, written
  from TensorRT's and pycuda's documentation (`tests/test_import_rules.py`).
- `ops` never imports PyTorch (the deploy image has none). TensorRT and pycuda reach `ops` only through
  `khai.core.cv.loading` inside the methods, never an import statement (khai's gear tests keep them out
  of the deployment steps).
- CUDA runs in `ops.cuda.context.cuda_context`: the device's primary context (TensorRT's too), pushed for
  the block and popped however it ends. Never `pycuda.autoinit`.
- Only TensorRT API that 10.3 (Jetson, L4T) has; newer API behind `hasattr`. Python 3.10 syntax.
- The plug-in declares its khai API majors as `khai_api={"op": <khai.op.api major>, "core": <khai.core.cv.api major>}` on the `StackPlugin` in `ops/plugin.py`; `plugins.active()` refuses a plug-in that declares none or the wrong majors — bump the declaration with the API the plug-in builds against.
- An op decides nothing from its own defaults: every decision value arrives in the Job.
- An op or step that is not built fails with `not_implemented`, never a stub that succeeds. A registered
  skeleton method sets `built = False`: `khai-op describe` reports it and the host routes no Job to it.
- `tests/ops/fixtures/trtexec/golden.json` is the `trtexec` command the model stack built before the engine
  build moved here: `ops/trt/trtexec.py` `command` must keep reproducing it.
- Keep imports free of I/O and optional GPU initialization.

## Commits and tests

Title `[KHAI-<id>][<Type>] <imperative title>`, `git commit -s`, no `Co-Authored-By`; commit locally.
`make dev` installs `khai[op]` plus this project editable in `.venv`: the `khai` requirement is the Makefile's `KHAI_SPEC` — the editable sibling `-e $(TAO_KHAI)/khai[op]` (default `../tao-khai`) when its `pyproject.toml` is there, else `khai[op]@git+…tao-khai.git@$(KHAI_REF)` (`KHAI_REF ?= khai`); `KHAI_SPEC='dist/khai-<version>-py3-none-any.whl[op]'` installs a built wheel and `KHAI_INDEX_URL` adds `--extra-index-url`.  `make test`
runs pytest; `make lint` runs lint-imports; `make wheels` builds the wheels in place, from the checkout
(with uv, or `python3.12` and pip when uv is missing); `make image` builds the container from the `dist/`
wheels and fails unless every module imports in it (`make image-check` checks an image alone; needs Docker).

On the deploy base image (`BASE_IMAGE`, default `nvcr.io/nvidia/tensorrt:26.03-py3`): `make image-dev` makes
`.venv-image` once (the base's Python and TensorRT, editable `khai[op]` and this project, pycuda built by
the base's nvcc); `make image-test` runs pytest there, the `gpu` tests included; `make image-shell` opens
a shell. `GPUS` (default `--gpus all`, which needs Docker's nvidia runtime) can be
`--device nvidia.com/gpu=all` where only CDI is set up.
