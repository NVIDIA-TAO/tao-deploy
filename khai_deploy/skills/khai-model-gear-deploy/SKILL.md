---
name: khai-model-gear-deploy
description: Use when running or debugging the model gear's ops in the deploy container (building TensorRT engines, measuring them on the GPU) - which KHAI step starts each op, when it fails, and what is not built yet.
---

# The model gear, ops of the deploy container

The model gear makes a small copy of the best model that meets the limits of its deployment. The gear itself is
KHAI's. This package holds only the ops that its steps start in the deploy container. A step is a step card in KHAI,
and a gear is a workflow file made of such steps:

| What | Where (tao-core) |
|---|---|
| What the gear does, and its ready workflow file | `khai/skills/model-gear/` |
| The two steps of this package: card (`skill.yaml`) and text (`SKILL.md`) | `khai/skills/model-gear/compile/`, `khai/skills/model-gear/measure/` |
| The rules that decide in the host | `khai/skills/model-gear/ladder/scripts/`, `khai/skills/model-gear/gear.py` |

Change a rule or the order of the steps there, not here. The steps that quantize and export the model start ops of
the PyTorch container (tao-pytorch, `khai_pytorch`).

## The ops

`references/ops.yaml` lists the ops with their inputs, outputs and methods, and names the step cards that start each
one. `tests/gear/test_ops_yaml.py` keeps it equal to the cards.

| Op | What it does | Component | Started by |
|---|---|---|---|
| `compile` | Builds an engine from each graph of an export (`CompileRequest`), with `engine.json` beside each. | `student.compile` | `model-gear/compile` |
| `measure` | Times the engines, and says whether the plan's limits hold (`EngineMeasureRequest`). | `student.check-deployment` | `model-gear/measure` |

An engine runs only on the type of GPU it was built on. So KHAI runs both steps on a worker with the GPU of the
deployment.

## `compile.tensorrt`

Builds every graph of the export (or those the request's `graphs` names) strongly typed on the Job's GPU: the
export's types decide each layer's precision, so the engine runs at the export's precision. Params (`methods.compile`):
`workspace_mb`, `optimization_level`, `batch` (`min` / `opt` / `max` of the dynamic batch axis), `hardware_compatibility`,
`timing_cache`, `strict_precision`, `max_aux_streams` (unset: TensorRT decides). The request's `plugins`
(`trt-plugin-library` objects) are loaded before the first build; `engine.json` lists them with the plugins each
registers, and counts the plugin layers by type. The Job fails typed, before any build, when:

| Cause | Error |
|---|---|
| `deployment.runtime` is not `trt` | `not_implemented` |
| `deployment.precision` differs from the export's (with `strict_precision`; without it the build goes on at the export's) | `invalid_arguments` |
| `deployment.batch` is outside `batch` (dynamic batch axis), or differs from the export's batch size (static) | `invalid_arguments` |
| A graph has a dynamic axis other than the first, or `export.json` / a listed file does not check out | `invalid_arguments` / `checksum_mismatch` |
| A plugin library is not staged, cannot be loaded, registers no plugin, or registers a plugin TensorRT's own library, an earlier library of the set or one loaded by an earlier build already registers (TensorRT keeps the first and drops the next silently) | `invalid_arguments` |
| No GPU, pycuda or TensorRT in the container | `not_available` |

A failed TensorRT build is `op_failed` with TensorRT's last errors. Building a large graph takes up to about 12 GB of
host memory.

## `measure.trt_latency`

Times the compiled engines (`EngineMeasureRequest`: every engine of `compiled`, or those `graphs` names) on the
Job's GPU, as the `student.check-deployment` component, and answers a `DeploymentCheck`. The engines are loaded
together at the deployment's `batch` (`params.batch` when the deployment sets none), then each is timed alone with
CUDA events on inputs of its shapes and types: `warmup_runs` untimed, then `timed_runs` timed. Each graph's numbers
are under `measured.graphs`: `latency_ms` (the median), `latency_p95_ms`, `throughput_per_s`, `memory_mb` (the
device memory its engine, execution context and I/O buffers took) and `engine_mb`. `params.combine` decides which
numbers are the measurement the guards read: `sum` (default: every timed graph's latency, p95, memory and size
added, one batch through each graph in turn) or one graph's name, e.g. `vision`. `holds`: every `system` guard of
the KPI holds on it. `target.estimated` is true unless the GPU is the deployment's device: `local`, or a GPU whose
name has a part of `deployment.device`'s (`a100` matches "NVIDIA A100 80GB PCIe"; vendor and family words, memory
sizes and form factors do not count). The Job fails typed when:

| Cause | Error |
|---|---|
| `deployment.runtime` is not `trt`, or `use_samples` is set (feeding dataset samples is not built) | `not_implemented` |
| A graph of `graphs` or `combine` is not a compiled (or timed) graph | `invalid_arguments` |
| An engine or `engine.json` is not staged, or they do not match | `invalid_arguments` / `checksum_mismatch` |
| An engine was built for another TensorRT version, platform or compute capability | `invalid_arguments` |
| An engine's `engine.json` lists a plugin library `compiled.plugins` does not name, or a library is not staged or cannot be loaded | `invalid_arguments` |
| The batch is outside an engine's batch range, or not a static engine's batch | `invalid_arguments` |
| No GPU, pycuda or TensorRT in the container | `not_available` |

The plugin libraries `compiled.plugins` names are loaded before the engines, with the same check as
`compile.tensorrt`'s.

## Not built yet

| What | Behaviour |
|---|---|
| Method `measure.trt_accuracy` | A registered skeleton: its Job fails with `not_implemented`. No step of KHAI uses it. The model gear scores the quantized PyTorch checkpoint, not the engine. |

## Where the ops run

Both ops run in the deploy container. The front matter of khai's `khai/skills/model-gear/SKILL.md` names the image (`images.deploy`). The
model stack of the PyTorch container also has a method for `measure`, `local_gpu`, which times a PyTorch checkpoint.
No step of KHAI uses it.
