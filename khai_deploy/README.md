# khai-deploy

The deploy part of the KHAI model gear: its gear (the step builders the host's workflow runner calls —
`check_deployment`, `measure_students`, `student_eval`, `compile`) and its ops (the `compile` methods
and the `deploy` stack plug-in of the operation container — TensorRT engine builds and on-target
measurement).

- `gear/` runs on the agent side: it may import `khai.core.cv` and the allowed `khai.harness.cv`
  modules; never `ops`, `khai.op`, another gear package, NumPy, PyTorch, PIL, SciPy or cv2.
- `ops/` runs in the deploy container: it may import `khai.core.cv` and `khai.op`; never `gear`,
  `khai.harness`, `khai_data_services` or `khai_pytorch`.

`lint-imports` keeps both contracts (see `pyproject.toml`); `tests/test_import_rules.py` keeps the rest:
no TAO package anywhere, no PyTorch in `ops`, TensorRT and pycuda only through the lazy loader, never
`pycuda.autoinit`.

```text
khai_deploy/
├── gear/                step builders (khai.gears "model_gear_deploy")
├── ops/                 plugin.py + methods/compile (khai.stacks "deploy")
│   ├── cuda/            pycuda: the CUDA context a Job runs in
│   └── trt/             TensorRT: lazy load, the logger into the Job's log
├── skills/khai-model-gear-deploy/   SKILL.md + references/ops.yaml
├── docker/Dockerfile    the deploy container (khai-op ENTRYPOINT, KHAI_STACK=deploy)
└── tests/gear tests/ops
```

tao-core is this repository's `tao-core` submodule, pinned to khai/tao-khai (`TAO_CORE`, default
`../tao-core`): run `git submodule update --init tao-core` in a fresh clone.

```bash
make dev      # editable khai[op] from $(TAO_CORE) plus this project
make test     # pytest
make lint     # lint-imports
make wheels   # build dist/*.whl for the image (this repo, khai)
make image    # docker build khai-deploy:dev from the wheels (needs Docker)

# on the deploy base image (TensorRT 10.16, CUDA 13.2, Python 3.12), sources mounted:
make image-dev    # once: .venv-image with editable khai[op], this project and pycuda
make image-test   # pytest there, gpu tests included (PYTEST_ARGS='-k cuda' narrows it)
make image-shell  # a shell there
# GPUS='--device nvidia.com/gpu=all' where Docker has CDI but no nvidia runtime
```
