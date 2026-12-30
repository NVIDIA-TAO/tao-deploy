# Where the code in `khai_deploy/` came from

This folder is the KHAI part of this repository. TAO's own code is not changed, and neither side
imports the other. The code was moved and renamed from the repositories below; behaviour is unchanged.

| Folder | Holds | From |
|---|---|---|
| `ops/` | The compile method and the deploy stack's Job component (op side) | khai-cv `model_gear/compile/`, the compile row of `core/runtime/model_gear.py` |
| `skills/khai-model-gear-deploy/` | The skill and its list of ops | new |
| `tests/gear/test_ops_yaml.py`, `tests/ops/` | ops.yaml against khai's deployment steps; the ops' tests | the same repositories' tests |
| `docker/` | The deploy op image (TensorRT base) | new |

Sources: khai-cv `120c0ee`, khai-harness `9be804b`, khai-core `e01007e`.

## Names

| Before | Now |
|---|---|
| `khai_cv` modules of this gear | `khai_deploy.ops` |
| Shared code: `khai_core.cv`, `khai_harness.cv`, the op service of `khai_cv` | `khai.core.cv`, `khai.harness.cv`, `khai.op` (the `khai` distribution in tao-core) |

The distribution is `khai-deploy`. It is found through the `khai.stacks` entry point (op side). The
deployment steps, once `khai_deploy.gear`, moved back to khai
(`khai/skills/model-gear/compile/`, `khai/skills/model-gear/measure/`), so the host needs no install of this repository.

## Notes

- tao-core is this repository's `tao-core` submodule, pinned to khai/tao-khai. Until `khai` is published
  as a package, `make dev`, `make wheels` and `make image` read it from there (`TAO_CORE`, default `../tao-core`).
- The image is `khai-deploy:dev`. It installs wheels only.
