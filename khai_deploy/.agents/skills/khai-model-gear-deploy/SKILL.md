---
name: khai-model-gear-deploy
description: Use when running or debugging the model gear's deployment steps (deployment check, student scoring on the target, compile) - what each step does, where it stops, and what is not built yet.
---

# The model gear, deploy part

The deployment step declarations live here in `gear/steps.yaml`; the host consumes them through
image describe metadata. The other model-gear steps (`fit`, `search_student`, `distill`,
`keep_pareto`, `quantize`) belong to tao-pytorch's model gear. A rule decides from numbers and metadata only;
the measuring and the compiling are Jobs in an operation container.

## Workflow

The model image publishes `gear/workflows/compress.yaml`. Its deployment
steps are `measure_students` and `student_eval` in each search round, and `compile` and `student_eval` in the
final section, where `compile` builds from the `export` step just before it. `check_deployment` is a step type
of the catalog that no predefined workflow uses.

**`compress` does not build today**: its first step, `fit` (in khai's `model_gear`), is not built, and neither
is `measure_students`.

## The deployment steps

| Step | What it does | Runs | Component | Op | Stops when |
|---|---|---|---|---|---|
| `check_deployment` | Measures compiled engines with synthetic inputs and judges system guards; requires the `engine` slot. | Job | `student.check-deployment` | `measure` | the guards hold: `deployment_met` |
| `measure_students` | Profiles every candidate on the target before any training. | not built | none | none | not built |
| `student_eval` | Scores the students, or the chosen student, on a dataset role against the KPI, measured where they deploy. A search round's scores join the search history. | Job | `student.evaluate` | `measure` | never |
| `compile` | Builds an engine for the deployment target from each graph of the chosen student's export (`CompileRequest`: the `exported` slot), with `engine.json` beside each; the engine slot reads the whole result (`Compiled`). | Job | `student.compile` | `compile` | never |

## Decisions

None. This package has no decision point, registers no in-process component and never parks a step to ask.

## What is asked

Nothing.

## Not built yet

| What | Behaviour |
|---|---|
| Step `measure_students` | Building a workflow that uses it fails with `not_implemented`: profiling candidates on the target before training needs a measure component for students. |
| Method `measure.trt_latency` `use_samples: true` | Fails explicitly: it times synthetic inputs only. Checkpoint timing uses PyTorch's separate `checkpoint.measure` and explicitly selected `local_gpu`, not the compiled-engine checker. |
| Step `compile` to method `compile.tensorrt` | The method is built (below) and takes a `CompileRequest` (the exported model and the deployment); the step's build list sends the `exported` slot the export step gives. |

## `compile.tensorrt`

Builds one TensorRT engine per graph of an export with the image's `trtexec`, on the Job's GPU. Input: the
exported model (`export.json`, `khai.export.v1`, and every file it lists) and the deployment target. Output:
each engine with its `engine.json` (`khai.engine.v1`), the worker's hardware profile and the timing cache.

| Parameter | What it sets |
|---|---|
| `batch` (`min`, `opt`, `max`) | The optimization profile of every input with a dynamic batch (the only dynamic axis an engine takes). |
| `workspace_mb` | The builder workspace. |
| `optimization_level`, `hardware_compatibility` | Passed to the builder when they are not TensorRT's own (3, none). |
| `timing_cache` | Keep a timing cache: the request's is reused, the updated one returned. |
| `strict_precision` | True: a deployment precision other than the export's is refused. False: an FP32 export may be lowered to FP16 by the builder. |

A quantized export (FP16 cast, INT8 / FP8 Q/DQ) is built strongly typed; an unquantized one in FP32. The build
is refused, before it starts, for another runtime than `trt`, a precision TensorRT cannot reach from the
export, a dynamic axis other than the batch, or a deployment batch the engine would not take. A failed build
fails the Job with `trtexec`'s last lines.

## Where the ops run

`student.check-deployment` is deploy-owned and accepts `Compiled` engines. Its graph selection,
origin digests, precision and build hardware are verified before timing. Every requested device
qualifier and the requested precision must match for a result to satisfy a deployment guard.
`combine: sum` adds per-graph summaries, not joint pipeline timings: with multiple graphs the result
is an estimate and cannot satisfy guards. Select a graph for its observed timing. Estimated results
are still reported but never set `holds`. CPU tests do not qualify GPU execution.

The method a Job carries decides which container can run it. `measure` with `trt_latency` / `trt_accuracy`
(the default) runs in the deploy container; with `local_gpu`, in the PyTorch container (stack `model`). `compile` is an operation of the `deploy` stack and runs in the deploy container.
khai's built-in config (`khai/apps/config/khai-cv.json`) picks the image per operation: `compile` and `measure`
in the deploy image.
`ops.yaml` lists the ops this package starts.
