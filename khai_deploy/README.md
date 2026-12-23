# khai-deploy

The deploy part of the KHAI model gear: its ops (the `compile` methods and the `deploy` stack plug-in
of the operation container — TensorRT engine builds and on-target measurement). The deployment steps
(`check_deployment`, `measure_students`, `student_eval`, `compile`) are declared here
(`gear/steps.yaml`), with the component this image runs (`gear/components.yaml`, generated from
`contracts.py`: the compiler's and the engine measurements' request and result classes). tao-khai
carries no rule, contract class or name of this stack: its module (`ops/modules.py`) is text here.

`student.check-deployment` belongs to this image and accepts `EngineMeasureRequest.compiled`
(`Compiled`, including verified engine and metadata refs), not a checkpoint. Its
`check_deployment` step needs the `engine` slot produced by `compile`; it needs no dataset for
synthetic timing. PyTorch checkpoint timing uses the distinct `checkpoint.measure` component
with `measure.local_gpu`. `student.evaluate` still scores checkpoints in the model image.

`measure.trt_latency` is implemented: staged engine/origin validation, runtime/platform/CPU/GPU
compatibility checks, CUDA-event median/p95, throughput, resident memory and system-guard
judgment. Parameters are described by the image: warm-up/timed runs, batch, `combine` (`sum` or
one selected graph) and `use_samples`. Dataset-backed timing (`use_samples: true`) and
`measure.trt_accuracy` remain unimplemented and fail explicitly. `sum` adds independently
measured graph summaries, not a jointly timed pipeline. A different target GPU is marked
estimated; real-image/GPU qualification is still required.

`tests/ops/test_measure_trt_latency_gpu.py` exercises real `trtexec` builds and CUDA timings in
the deploy image. CPU fixture tests are not GPU performance evidence.

- `ops/` runs in the deploy container: it may import `khai.core.cv`, `khai.op` and `contracts`
  (which imports `khai.core` and pydantic only); never
  `khai.harness`, `khai_data_services` or `khai_pytorch`.

`lint-imports` keeps the contract (see `pyproject.toml`); `tests/test_import_rules.py` keeps the rest:
no TAO package anywhere, no PyTorch in `ops`, TensorRT and pycuda only through the lazy loader, never
`pycuda.autoinit`.

```text
khai_deploy/
├── contracts.py         the request / result classes of the compiler and the engine measurements
├── gear/                steps.yaml + components.yaml (generated)
├── ops/                 plugin.py + modules.py + methods/compile (khai.stacks "deploy")
│   ├── cuda/            pycuda: the CUDA context a Job runs in, the worker's hardware profile
│   └── trt/             TensorRT: lazy load, the logger into the Job's log, the trtexec build, the engine load
├── .agents/skills/khai-model-gear-deploy/   SKILL.md + references/ops.yaml
├── docker/Dockerfile    the deploy container (khai-op ENTRYPOINT, KHAI_STACK=deploy)
└── tests/gear tests/ops
```

tao-khai is this repository's `tao-core` submodule, pinned to khai/tao-khai (`TAO_KHAI`, default
`../tao-khai`): run `git submodule update --init tao-core` in a fresh clone.

```bash
make dev          # khai[op] (KHAI_SPEC: editable $(TAO_KHAI)/khai when present, else the
                  #   git pin KHAI_REF, a wheel path, or KHAI_INDEX_URL) plus this project
make test         # pytest
make lint         # lint-imports
make wheels       # build dist/*.whl in place (this repo, khai), with uv or else python3.12 and pip
make image        # docker build khai-deploy:dev from the wheels, then image-check it (needs Docker)
make image-check  # every module of the image must import in it (KHAI_DEPLOY_IMAGE, default khai-deploy:dev)

# on the deploy base image (TensorRT 10.16, CUDA 13.2, Python 3.12), sources mounted:
make image-dev    # once: .venv-image with editable khai[op], this project and pycuda
make image-test   # pytest there, gpu tests included (PYTEST_ARGS='-k cuda' narrows it)
make image-shell  # a shell there
# GPUS='--device nvidia.com/gpu=all' where Docker has CDI but no nvidia runtime
```
