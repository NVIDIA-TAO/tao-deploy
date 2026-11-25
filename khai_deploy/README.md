# khai-deploy

The deploy part of the KHAI model gear: its ops (the `compile` methods and the `deploy` stack plug-in
of the operation container — TensorRT engine builds and on-target measurement). The deployment steps
the host's workflow runner calls (`check_deployment`, `measure_students`, `student_eval`, `compile`)
are khai's own, `khai.harness.cv.runner.gears.model_gear.deploy` in tao-khai.

- `ops/` runs in the deploy container: it may import `khai.core.cv` and `khai.op`; never
  `khai.harness`, `khai_data_services` or `khai_pytorch`.

`lint-imports` keeps the contract (see `pyproject.toml`); `tests/test_import_rules.py` keeps the rest:
no TAO package anywhere, no PyTorch in `ops`, TensorRT and pycuda only through the lazy loader, never
`pycuda.autoinit`.

```text
khai_deploy/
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
make dev          # editable khai[op] from $(TAO_CORE) plus this project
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
