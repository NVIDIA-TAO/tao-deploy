---
name: khai-model-gear-deploy
description: Use when running or debugging the model gear's deployment steps (deployment check, student scoring on the target, compile) - what each step does, where it stops, and what is not built yet.
---

# The model gear, deploy part

The rules of the model gear's steps that decide about the deployment — measuring a model where it runs and
compiling it for its target — are khai's (tao-khai `khai/harness/cv/runner/gears/model_gear/deploy.py`); this
package holds the ops they start. The other model-gear steps (`fit`, `search_student`, `distill`,
`keep_pareto`, `quantize`) are beside them in khai's `model_gear`. A rule decides from numbers and metadata only;
the measuring and the compiling are Jobs in an operation container.

## Workflow

One workflow, a configuration file in khai: `khai/core/cv/workflows/model_gear/compress.yaml`. Its deployment
steps are `measure_students` and `student_eval` in each search round, and `compile` and `student_eval` in the
final section, where `compile` builds from the `export` step just before it. `check_deployment` is a step type
of the catalog that no predefined workflow uses.

**`compress` does not build today**: its first step, `fit` (in khai's `model_gear`), is not built, and neither
is `measure_students`.

## The deployment steps

| Step | What it does | Runs | Component | Op | Stops when |
|---|---|---|---|---|---|
| `check_deployment` | Measures a checkpoint where it runs, timed on samples of a dataset role, and says whether the KPI's guards hold. | Job | `student.check-deployment` | `measure` | the guards hold: `deployment_met` |
| `measure_students` | Profiles every candidate on the target before any training. | not built | none | none | not built |
| `student_eval` | Scores the students, or the chosen student, on a dataset role against the KPI, measured where they deploy. A search round's scores join the search history. | Job | `student.evaluate` | `measure` | never |
| `compile` | Builds an engine for the deployment target from each graph of the chosen student's export (`CompileRequest`: the `exported` slot), with `engine.json` beside each; the engine slot reads the whole result (`Compiled`). | Job | `student.compile` | `compile` | never |

## Decisions

None. This package has no decision point, registers no in-process component and never parks a step to ask.

## What is asked

Nothing.

## `compile.tensorrt`

Builds every graph of the export (or those the request's `graphs` names) strongly typed on the Job's GPU: the
export's types decide each layer's precision, so the engine runs at the export's precision. Params (`methods.compile`):
`workspace_mb`, `optimization_level`, `batch` (`min` / `opt` / `max` of the dynamic batch axis), `hardware_compatibility`,
`timing_cache`, `strict_precision`. The Job fails typed, before any build, when:

| Cause | Error |
|---|---|
| `deployment.runtime` is not `trt` | `not_implemented` |
| `deployment.precision` differs from the export's (with `strict_precision`; without it the build goes on at the export's) | `invalid_arguments` |
| `deployment.batch` is outside `batch` (dynamic batch axis), or differs from the export's batch size (static) | `invalid_arguments` |
| A graph has a dynamic axis other than the first, or `export.json` / a listed file does not check out | `invalid_arguments` / `checksum_mismatch` |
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
| The batch is outside an engine's batch range, or not a static engine's batch | `invalid_arguments` |
| No GPU, pycuda or TensorRT in the container | `not_available` |

## Not built yet

| What | Behaviour |
|---|---|
| Step `measure_students` | Building a workflow that uses it fails with `not_implemented`: profiling candidates on the target before training needs a measure component for students. |
| Method `measure.trt_accuracy` | A registered skeleton in the deploy stack: a `student_eval` Job fails with `not_implemented`. |
| Steps sending engines | `trt_latency` is the default `measure` method, but `check_deployment` still sends a checkpoint, which it cannot time: its Job fails with `invalid_arguments` until khai's step sends the compiled engines. `local_gpu` (the model stack: times the PyTorch model on the worker's device) runs only when chosen, e.g. `methods.measure.default: local_gpu` in the site's CV defaults, and only where `measure` Jobs go to the PyTorch image: khai's built-in config sends them to the deploy image. |

## Where the ops run

The method a Job carries decides which container can run it. `measure` with `trt_latency` / `trt_accuracy`
(the default) runs in the deploy container; with `local_gpu`, in the PyTorch container (stack `model`). `compile` is an operation of the `deploy` stack and runs in the deploy container.
khai's built-in config (`khai/apps/config/khai-cv.json`) picks the image per operation: `compile` and `measure`
in the deploy image.
`ops.yaml` lists the ops this package starts.
