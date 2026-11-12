# khai-deploy

The deploy part of the KHAI model gear: its gear (the step builders the host's workflow runner calls —
`check_deployment`, `measure_students`, `student_eval`, `compile`) and its ops (the `compile` methods
and the `deploy` stack plug-in of the operation container — TensorRT engine builds and on-target
measurement).

- `gear/` runs on the agent side: it may import `khai.core.cv` and the allowed `khai.harness.cv`
  modules; never `ops`, `khai.op`, another gear package, NumPy, PyTorch, PIL, SciPy or cv2.
- `ops/` runs in the deploy container: it may import `khai.core.cv` and `khai.op`; never `gear`,
  `khai.harness`, `khai_data_services` or `khai_pytorch`.

`lint-imports` keeps both contracts (see `pyproject.toml`).

```text
khai_deploy/
├── gear/                step builders (khai.gears "model_gear_deploy")
├── ops/                 plugin.py + methods/compile (khai.stacks "deploy")
├── skills/khai-model-gear-deploy/   SKILL.md + references/ops.yaml
├── docker/Dockerfile    the deploy container (khai-op ENTRYPOINT, KHAI_STACK=deploy)
└── tests/gear tests/ops
```

tao-core is a sibling checkout, not a submodule: `TAO_CORE` (default `../../tao-khai`) names it
until its commits are pushed and pinned; a fresh clone needs that sibling checkout.

```bash
make dev      # editable khai[op] from $(TAO_CORE) plus this project
make test     # pytest
make lint     # lint-imports
make wheels   # build dist/*.whl for the image (this repo, khai)
make image    # docker build khai-deploy:dev from the wheels (needs Docker)
```
