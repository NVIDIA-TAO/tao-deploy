---
name: khai-model-gear-deploy
description: Use when running or debugging the model gear's deployment steps (deployment check, student scoring on the target, compile) - what each step does, where it stops, and what is not built yet.
---

# The model gear, deploy part

This package holds the rules of the model gear's steps that decide about the deployment: measuring a model where
it runs and compiling it for its target. The other model-gear steps (`fit`, `search_student`, `distill`,
`keep_pareto`, `quantize`) are in the package `khai_pytorch.gear`, in tao-pytorch. A rule decides from numbers
and metadata only; the measuring and the compiling are Jobs in an operation container.

## Workflow

One workflow, a configuration file in khai: `khai/core/cv/workflows/model_gear/compress.yaml`. Of its steps,
this package builds `measure_students` and `student_eval` in each search round, and `compile` and `student_eval`
in the final section. `check_deployment` is a step type of the catalog that no predefined workflow uses.

**`compress` does not build today**: its first step, `fit` (in `khai_pytorch.gear`), is not built, and neither
is `measure_students` here.

## Steps of this package

| Step | What it does | Runs | Component | Op | Stops when |
|---|---|---|---|---|---|
| `check_deployment` | Measures a checkpoint where it runs, timed on samples of a dataset role, and says whether the KPI's guards hold. | Job | `student.check-deployment` | `measure` | the guards hold: `deployment_met` |
| `measure_students` | Profiles every candidate on the target before any training. | not built | none | none | not built |
| `student_eval` | Scores the students, or the chosen student, on a dataset role against the KPI, measured where they deploy. A search round's scores join the search history. | Job | `student.evaluate` | `measure` | never |
| `compile` | Compiles the chosen student for its deployment target. | Job | `student.compile` | `compile` | never |

## Decisions

None. This package has no decision point, registers no in-process component and never parks a step to ask.

## What is asked

Nothing.

## Not built yet

| What | Behaviour |
|---|---|
| Step `measure_students` | Building a workflow that uses it fails with `not_implemented`: profiling candidates on the target before training needs a measure component for students. |
| Method `compile.tensorrt` | A registered skeleton in the deploy stack: a `compile` Job fails with `not_implemented`. |
| Methods `measure.trt_latency`, `measure.trt_accuracy` | Registered skeletons in the deploy stack. `trt_latency` is the default `measure` method, so a `check_deployment` or `student_eval` Job fails with `not_implemented` until it is built. `local_gpu` (the model stack: times the PyTorch model on the worker's device) runs only when chosen, e.g. `methods.measure.default: local_gpu` in the site's CV defaults. |

## Where the ops run

The method a Job carries decides which container can run it. `measure` with `trt_latency` / `trt_accuracy`
(the default) runs in the deploy container; with `local_gpu`, in the PyTorch container (stack `model`). `compile` is an operation of the `deploy` stack and runs in the deploy container.
`ops.yaml` lists the ops this package starts.
