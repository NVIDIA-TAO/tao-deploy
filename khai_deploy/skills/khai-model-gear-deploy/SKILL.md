---
name: khai-model-gear-deploy
description: Use when running or debugging the model gear's ops in the deploy container (building TensorRT engines and plugins, running engines on input tensors, measuring and profiling them on the GPU) - which KHAI step starts each op, when it fails, and what is not built yet.
---

# The model gear, ops of the deploy container

The model gear makes a given model fast enough for a device. The gear itself is KHAI's. This package holds only its ops
that run in the deploy container. KHAI starts each one as a Job, from a step card, and each is a command too:
`khai-op <name>`. There is no ready workflow file: an agent chooses the ops and their order.

| What | Where (tao-core) |
|---|---|
| What the gear does, and how an agent composes its ops | `khai/skills/model-gear/SKILL.md` |
| The steps of this package: card (`skill.yaml`) and text (`SKILL.md`) | `khai/skills/model-gear/{compile,measure,run-engine,build-plugin,profile-engine,profile-kernels}/` |

The steps that export the model, quantize it and change its graphs start ops of the PyTorch container (tao-pytorch,
`khai_pytorch`).

## The ops

`references/ops.yaml` lists the ops with their inputs, outputs and methods, and names the step cards that start each
one. `tests/gear/test_ops_yaml.py` keeps it equal to the cards.

| Op | What it does | Component | Started by |
|---|---|---|---|
| `compile` | Builds an engine from each graph of an export (`CompileRequest`), with `engine.json` beside each. | `student.compile` | `model-gear/compile` |
| `measure` | Times the engines, and says whether the plan's limits hold (`EngineMeasureRequest`). | `student.check-deployment` | `model-gear/measure` |
| `run_engine` | Runs an engine on input tensors, and keeps its raw outputs. | `student.run-engine` | `model-gear/run-engine` |
| `build_plugin` | Builds CUDA C++ sources into a TensorRT plugin library, which `compile` loads. | `student.build-plugin` | `model-gear/build-plugin` |
| `profile_engine` | Finds where an engine's GPU time goes, per layer and per stage (nsys). | `student.profile-engine` | `model-gear/profile-engine` |
| `profile_kernels` | Reads the hardware counters of chosen layers' kernels (ncu). | `student.profile-kernels` | `model-gear/profile-kernels` |

An engine runs only on the type of GPU it was built on. So KHAI runs these steps on a worker with the GPU of the
deployment.

## `compile.tensorrt`

Builds every graph of the export (or those the request's `graphs` names) on the Job's GPU. `build_mode` says who decides
each layer's precision:

- `fp16` (default; `trtexec --fp16`): TensorRT runs each layer in FP16 or FP32, whichever is faster, and in INT8 or FP8
  where the export has Q/DQ nodes. It is often faster, as TensorRT is freer to choose layouts, but not always. An
  unquantized export becomes an FP16 engine: check its outputs (`run_engine`), values over FP16's range become infinite or NaN.
- `strongly_typed`: the export's types. Use it to keep layers in FP32 that `quantize` left there, or an FP32 engine.

A deployment that asks for `fp32` is built strongly typed, and so is everything with TensorRT 11, which has no other mode
(the log says so); `build.strongly_typed` in `engine.json` is how the engine was built. To choose, build both and
compare them (`measure`, `run_engine`).

The other params (`methods.compile`): `workspace_mb`, `optimization_level`, `batch` (`min` / `opt` / `max` of the dynamic
batch axis), `hardware_compatibility`, `timing_cache`, `strict_precision`, `max_aux_streams` (unset: TensorRT decides). The request's `plugins`
(`trt-plugin-library` objects) are loaded before the first build; `engine.json` lists them with the plugins each
registers, and counts the plugin layers by type. The Job fails typed, before any build, when:

| Cause | Error |
|---|---|
| `deployment.runtime` is not `trt` | `not_implemented` |
| `deployment.precision` differs from the engine's: the export's, or `fp16` for an unquantized export with `build_mode` `fp16` (with `strict_precision`; without it the build goes on) | `invalid_arguments` |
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
CUDA events on inputs of its shapes and types: `warmup_runs` untimed, then `timed_runs` timed. `params.cuda_graph`
(default true) launches the engine as one captured CUDA graph, as `trtexec --useCudaGraph` does, which leaves out the gaps
of launching its kernels one by one; set it to false to time an application that does not use CUDA graphs. An engine CUDA
cannot capture is launched normally: `cuda_graph` in the numbers says how it was timed. Each graph's numbers
are under `measured.graphs`: `latency_ms` (the median), `latency_p95_ms`, `latency_p99_ms`, `throughput_per_s`,
`memory_mb` (the device memory its engine, execution context and I/O buffers took) and `engine_mb`. `params.combine` decides which
numbers are the measurement the guards read: `sum` (default: every timed graph's latency, p95, p99, memory and size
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

`target.gpu_state` says at which clocks and power setting it was timed: `clock_mhz` (the median of the GPU clock, sampled
during the timed runs), `clock_lowest_mhz`, `clock_limit_mhz` (the highest the GPU may run at now), and on a Jetson
`clocks_locked` and `power_mode` (e.g. `MAXN`), on another GPU `memory_clock_mhz` and `power_limit_w`. A field the machine
does not give is left out or null. The container does not see a Jetson's power mode unless the host's files are mounted:
`-v /var/lib/nvpmodel:/var/lib/nvpmodel:ro -v /etc/nvpmodel.conf:/etc/nvpmodel.conf:ro`. A guard may name any number of
`measured`, e.g. `latency_p99_ms`; with the default 100 `timed_runs` the p99 is about the second slowest run, so time 1000
or more to judge it.

A Thor times the same engine at one of two levels, about 5% apart, and moves between them from one run to the next or
within one: 33.5 or 31.9 ms for the FFS d48 engine. `gpu_state` does not tell them apart: the GPU clock is at its maximum
in both. Neither a longer warm-up nor locking the clocks (`sudo jetson_clocks`: GPU, CPU and memory at their maximum) keeps
it at one. Memory beyond the GPU's cache is slower at the slow level, arithmetic is not; why is not known. So compare
engines only in alternating calls (A, B, A, B, ...), at least three of each, and only calls of the same level.

## `run_engine.tensorrt`

Runs one compiled engine (`EngineRunRequest`: the engine of `graph`, or the only one of `compiled`) on samples of
input tensors on the Job's GPU, as the `student.run-engine` component, and keeps every output as it came out
(`EngineOutputs`). Each sample has an `id` and, for each engine input by name, an `.npy` (`model-input-tensor`) that
is fed as it is: no cast, no preprocessing. The plugin libraries `compiled.plugins` names are loaded first. After
`warmup_runs` untimed runs on the first sample (params `methods.run_engine`), each sample runs once; each output is
written as an `.npy` of the engine's element type and shape (`model-output-tensor`), and the manifest
(`khai.engine-outputs.v1`, the result's `outputs`) names them by sample and output, in the request's order, with the
engine's digest and the GPU. Nothing is timed: timing is `measure`'s. Every sample is checked before the GPU is
used; the Job fails typed when:

| Cause | Error |
|---|---|
| `graph` is missing while `compiled` has several engines, names no compiled engine, or a sample id repeats | `invalid_arguments` |
| The engine, its `engine.json` or a plugin library is not staged, or they do not match | `invalid_arguments` / `checksum_mismatch` |
| The engine was built for another TensorRT version, platform or compute capability | `invalid_arguments` |
| The engine needs a plugin library `compiled.plugins` does not name, or a library cannot be loaded | `invalid_arguments` |
| A sample's inputs are not the engine's (missing or extra names), not staged, not `.npy`, of another element type or shape, of a batch outside the profile, or of different batches | `invalid_arguments` / `checksum_mismatch` |
| No GPU, pycuda or TensorRT in the container | `not_available` |

## `build_plugin.nvcc`

Builds custom layers' source files (`PluginBuildRequest`) into one TensorRT plugin library on the Job's GPU, as the
`student.build-plugin` component, and answers a `PluginBuild`: `library` (`trt-plugin-library`, for `compile`'s
`plugins`), `plugins` (the name, version and namespace of each plugin it registers), `log` (the nvcc command and what
it wrote, with each kernel's registers and spills) and `hardware`.

- `sources`: each file's `path` in the source tree and its content (`trt-plugin-source`). Every `.cu`, `.cpp`, `.cc`
  and `.cxx` file is compiled and linked into the library; any other file (headers) is there to include, by its path
  from the root of the tree or from the including file. A path has letters, digits and `_ . + -` only.
- `defines`: macros to set, e.g. `{"FFS_UP_EXPLICIT": 1}`: the way to build a variant of the code. There is no field
  for other compiler flags.
- Params (`methods.build_plugin`): `cxx_standard`, `optimization_level` (of the host code), `timeout_s`.

The code is built for this GPU's compute capability only and against this container's TensorRT, so build it where
`compile` runs. The library is then loaded in a fresh process to see what it registers, with the same check as
`compile.tensorrt`'s. That says TensorRT can load it, not that a plugin computes the right numbers: compile an engine
with it and compare the outputs (`run_engine`). It fails typed when:

| Cause | Error |
|---|---|
| The request is not a source tree (a repeated or unsafe path, nothing to compile), or a source is not staged | `invalid_arguments` / `checksum_mismatch` |
| The sources do not compile or link: the message quotes the first errors, the Job's log has the whole output | `invalid_arguments` |
| The library cannot be loaded, registers no plugin, or registers one TensorRT already has | `invalid_arguments` |
| nvcc does not finish within `timeout_s` | `op_failed` |
| No GPU, pycuda, TensorRT, its headers or nvcc in the container | `not_available` |

## `profile_engine.nsys`

Finds where one compiled engine's GPU time goes (`EngineProfileRequest`: the engine of `graph`, or the only one of
`compiled`), as the `student.profile-engine` component, and answers an `EngineProfile`. (The operation `profile` is
another one: a dataset's.) The engine runs in a process of its own under Nsight Systems, on inputs of its shapes and
types: `warmup_runs`, then `profiled_runs` that are averaged, at `params.batch`. TensorRT marks each layer in the trace,
so every kernel is counted under the layer that launched it.

- `totals`: `gpu_ms` (every kernel and copy of a run added), `span_ms` (from the first one's start to the last one's
  end), `launches`, and `unattributed_ms` (the part of `gpu_ms` outside every layer, normally 0).
- `slowest_layers`: the `params.top_layers` slowest, each with its `ms`, `share` of `gpu_ms`, TensorRT's `tactic` or the
  `plugin` type. `profile` (`khai.engine-profile.v1`) has every layer, with the ONNX nodes fused into it and its kernels.
- `stages`: the time per part of the model, when the request names them: a list of `{"stage", "nodes"}`, where a node is
  an ONNX node's name or a pattern with `*`, e.g. `{"stage": "feature", "nodes": ["/feature/*"]}`. A node belongs to the
  stage that names it, else to the first with a pattern it fits; a layer, to the stage of most of its nodes. `unassigned`
  has what no stage takes: layers TensorRT added to move or convert a tensor, and nodes you did not name. When its share
  is large, look at the `nodes` of its layers in `profile` and name them. A graph with nodes that have no module in their
  name (`/GridSample_13`) needs those named one by one, from the order of the nodes in the ONNX file.
- `trace`: nsys's own report, to open in Nsight Systems.

Use it to say which layers to work on, not how long a run takes: the trace slows the launches, and the engine is launched
kernel by kernel. `measure` gives the latency. A stage's `ms` compares between two engines profiled the same way, but a
small difference needs several alternating calls, as in `measure`. TensorRT's own per-layer profile
(`trtexec --dumpProfile`) gives wrong times to the layers of an engine with plugin layers; this one does not use it.
To see what limits a slow layer, give its name to `profile_kernels`. It fails typed when:

| Cause | Error |
|---|---|
| `graph` is missing while `compiled` has several engines or names none, a stage is given twice or named `unassigned`, or a node is in two stages | `invalid_arguments` |
| The engine, its `engine.json` or a plugin library is not staged or does not match, was built for another GPU or TensorRT, or the batch is not one it takes: as `run_engine` | `invalid_arguments` / `checksum_mismatch` |
| nsys fails, does not finish within `timeout_s`, or its trace lacks some of the runs | `op_failed` |
| No nsys, GPU, pycuda or TensorRT in the container | `not_available` |

## `profile_kernels.ncu`

Reads the hardware counters of the kernels of chosen layers (`KernelProfileRequest`: the engine, and `layers` by the names
`profile_engine` gives), as the `student.profile-kernels` component, and answers a `KernelProfile`. Run it after
`profile_engine`, on the few layers worth work: Nsight Compute runs each kernel several times over.

- `layers`: for each requested layer its kernels, each with `counters` by ncu section and metric (`"Memory Throughput
  [%]"`; durations are in ns) and `bound`, from the section `SpeedOfLight`: `compute` or `memory` when that throughput is at least
  `params.busy_percent` of the GPU's peak, `both` when both are, `latency` when neither is above `params.idle_percent` (it
  waits for memory, or runs too few threads), else `unclear`. It is a hint: read the counters.
- `params.sections`: ncu's sections (`ncu --list-sections`), e.g. `WarpStateStats` for what the threads wait for,
  `MemoryWorkloadAnalysis`, `LaunchStats` for registers. More sections take more passes. `Occupancy` says how many threads
  run.
- `trace`: ncu's own report, to open in Nsight Compute.

A layer is found by the number of its launch, as layers share kernel names: every launch of those names is measured, and
the op checks that they are the launches of the trace. The durations are of kernels run alone: not the engine's.

The driver lets only administrators read counters unless it is told otherwise. A Jetson Thor allows it as it comes, in a
container without more privileges; a server often does not (`RmProfilingAdminOnly: 1` in `/proc/driver/nvidia/params`), and
its administrator can allow it with the nvidia module's option `NVreg_RestrictProfilingToAdminUsers=0`. It fails typed
when:

| Cause | Error |
|---|---|
| The engine has no such layer, a layer is given twice, or none of them launches a kernel | `invalid_arguments` |
| The engine, a plugin library or the batch does not fit: as `profile_engine` | `invalid_arguments` / `checksum_mismatch` |
| A profiler fails (a section ncu does not have) or does not finish within `timeout_s`, or the two runs launched other kernels | `op_failed` |
| This account may not read the counters, or no ncu, nsys, GPU, pycuda or TensorRT in the container | `not_available` |

## Jobs and commands

Every op runs as a Job (`khai-op run --job job.json ...`). `build_plugin`, `compile`, `run_engine`, `measure`,
`profile_engine` and `profile_kernels` are also commands (`evaluate --outputs` is a command only), for a workflow step or a shell that has no Job; each runs the same method, and takes what an earlier one wrote:

```bash
khai-op build_plugin --sources plugin/ --define FFS_UP_EXPLICIT=1 --output plugin_out/
khai-op compile --exported export/ --plugins plugin_out/libplugins.so --param optimization_level=5 --output engine/
khai-op run_engine --compiled engine/ --samples samples/ --output run/
khai-op evaluate --outputs run/ --task depth.stereo.v1 --data rows.jsonl --images images/ --reference eval/ --output score/
khai-op measure --compiled engine/ --param timed_runs=200 --output measure/
khai-op profile_engine --compiled engine/ --stages stages.json --output profile/
khai-op profile_kernels --compiled engine/ --layers /classifier/layers.0/Conv_myl4_6 --output kernels/
```

| Command | Takes | Writes into `--output` |
|---|---|---|
| `build_plugin` | `--sources` (files or a folder), `--defines` (a JSON file), `--define NAME=VALUE` | `libplugins.so`, `build.log`, `build.json` |
| `compile` | `--exported` (an export's folder, its `export.json`, or the export step's result), `--plugins`, `--graphs`, `--timing-cache`, `--deployment` (a JSON file; default: this machine's GPU) | `<graph>.engine`, `<graph>.engine.json`, `timing_cache.bin`, `plugins/`, `compile.json` |
| `run_engine` | `--compiled` (`compile`'s folder or `compile.json`), `--samples` (a folder of `<sample>/<input>.npy`, or a JSON list of `{id, inputs}`), `--graph` | `outputs/<sample>/<output>.npy`, `outputs.json` (the manifest), `run_engine.json` |
| `evaluate` | `--outputs` (`run_engine`'s folder), `--task`, `--data` (annotated rows; each `sample_id` is a sample of the run), `--images`, `--reference` (another run, or the folder of any `evaluate`, the checkpoint's too), `--gate METRIC=MAX_WORSE` (repeatable), `--option` | `measurements.json` (per sample), `evaluate.json` |
| `measure` | `--compiled` (as `run_engine`), `--graphs`, `--guards` (a JSON list of `{task, metric, max or min}`; only those of task `system` are judged), `--deployment` | `measure.json` |
| `profile_engine` | `--compiled` (as `run_engine`), `--graph`, `--stages` (a JSON list of `{stage, nodes}`) | `profile.json` (every layer), `trace.nsys-rep`, `profile_engine.json` |
| `profile_kernels` | `--compiled` (as `run_engine`), `--graph`, `--layers` (names from `profile_engine`) | `counters.ncu-rep`, `profile_kernels.json` |

- `--request FILE` takes the op's whole request instead, the one a Job carries; the other options go over it.
- The last JSON file of each row is the op's result, also printed on stdout. It names the files beside it as
  `{"path", "schema"}`. A document given to a command may name its files that way or by reference with a `file://` URI,
  whose digest is checked.
- Params: `--param NAME=VALUE` and `--params FILE` go over those of `--values` (what `python -m khai.core.cv values`
  prints), else over khai's shipped defaults. A nested param changes only the keys given: `--param 'batch={"opt": 2}'`.
- `measure` times one compile per call, at `--param batch=N` unless the deployment sets a batch. To compare two compiles,
  call it for each in turn, several times (A, B, A, B, ...), so that a drift of the clock reaches both. A guard that does
  not hold is a result (`holds: false`, exit code 0), not a failure.
- `evaluate` scores with the task's shared scorer, so an engine and its checkpoint compare number for number. Choose the
  gate for the use: any metric of the task, in its own unit (`--gate epe=0.01 --gate bad_2px=0.002`); without `--gate` it
  is the task's own (stereo depth: `bad_2px`, 0.002 worse), and a task without one needs `--gate`. The result has `holds`,
  how much worse each metric is (negative: better) and the sample that got worst; a gate that does not hold is a result,
  as for `measure`. The outputs must be the task's prediction as they are (stereo depth: `disparity`); outputs that need
  postprocessing are not scored. It is khai's own command, in both images, with no Job form and no `--request`.
- `compile` checks the graph against its `export.json` (digest, size, tensor names). Change a graph
  (e.g. to put a plugin's node in) with `khai-op edit_graph` of the PyTorch image, which writes both.
- A `/` or another character a file name cannot hold becomes `_` in `<output>.npy`; `outputs.json` has the tensor's name.
- Logs and the reason of a failure go to stderr; the exit code is the Job's: 2 for `invalid_arguments`, 3 for
  `not_implemented`, 20 for any other failure.

## Not built yet

| What | Behaviour |
|---|---|
| Method `measure.trt_accuracy` | A registered skeleton: its Job fails with `not_implemented`. No step of KHAI uses it. `khai-op evaluate --outputs` scores what `run_engine` kept. |

## Where the ops run

These ops run in the deploy container. The front matter of khai's `khai/skills/model-gear/SKILL.md` names the image
(`images.deploy_jetson`). The model stack of the PyTorch container also has a method for `measure`, `local_gpu`, which
times a PyTorch checkpoint. No step of KHAI uses it.
