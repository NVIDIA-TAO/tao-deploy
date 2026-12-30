# khai-deploy

The deploy part of the KHAI model gear: its ops (the `compile`, `measure`, `run_engine`, `build_plugin`,
`profile_engine` and `profile_kernels` methods and the `deploy` stack plug-in of the operation container — TensorRT
engine builds, on-target measurement, engine runs that keep the raw outputs, plugin library builds, per-layer
profiles and the kernels' hardware counters). The step cards that start them are khai's own,
`khai/skills/model-gear/*/` in tao-khai.

- `ops/` runs in the deploy container: it may import `khai.core.cv` and `khai.op`; never
  `khai.harness`, `khai_data_services` or `khai_pytorch`.

`lint-imports` keeps the contract (see `pyproject.toml`); `tests/test_import_rules.py` keeps the rest:
no TAO package anywhere, no PyTorch in `ops`, TensorRT and pycuda only through the lazy loader, never
`pycuda.autoinit`.

```text
khai_deploy/
├── ops/                 plugin.py + methods/, a folder per op (khai.stacks "deploy")
│   ├── commands/        the ops khai-op also offers as commands (every one)
│   ├── cuda/            pycuda: the CUDA context a Job runs in; nvcc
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

## Jetson Thor (arm64)

The base image is multi-arch, so the same Dockerfile builds the arm64 image. Build it on the Thor
itself (a native build: pycuda compiles there in about two minutes), from a copy of this folder and
`$(TAO_CORE)/khai` laid out as in the repository:

```bash
make wheels                                                              # anywhere: pure-Python wheels
make -o wheels image ARCH=arm64 KHAI_DEPLOY_IMAGE=khai-deploy:dev-arm64  # on the Thor, wheels in dist/
make image-dev image-test GPUS='--runtime nvidia --gpus all'             # on the Thor
```

- Docker on a Jetson needs the nvidia runtime named: `--gpus all` alone fails in the NVIDIA hook
  ("invoking the NVIDIA Container Runtime Hook directly ... is not supported"). Use
  `GPUS='--runtime nvidia --gpus all'`, or `--device nvidia.com/gpu=all` with CDI. The runtime also
  mounts the host's `/etc/nv_tegra_release`, which is how `ops/hardware.py` sees a Jetson.
- Checked on Jetson AGX Thor (L4T R38.2.2, driver 580.00, CUDA 13.0): TensorRT 10.16.0.72, nvcc 13.2
  for sm_110, nsys and ncu run in the container, ncu reads the GPU counters as the container's
  non-root user, and the tests pass, the gpu tests included.
- The driver's CUDA (13.0) is older than the image's (13.2), so CUDA runs in minor version
  compatibility mode and warns at start. Compile plugins and other CUDA code for the device's SM
  (`-arch=sm_110`) so the driver never has to JIT the image's newer PTX.
