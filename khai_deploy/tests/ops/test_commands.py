# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``khai-op compile``, ``run_engine``, ``measure`` and ``profile_engine``, and what the commands share
(``build_plugin``'s own are in ``test_build_plugin``).

Without a GPU, against a stand-in method: the request a command makes of each kind of input it takes, the params it
runs with, the files it writes. On the GPU (``make image-test``), as processes of their own: ``build_plugin``,
``compile``, ``run_engine``, ``measure`` and ``profile_engine`` one after another, each on what an earlier one wrote,
as written and as a workflow engine hands it on (every file by digest, under a ``file://`` URI).
"""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from khai.core.cv.container import Exit
from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import (
    Compiled,
    CompileRequest,
    DeploymentCheck,
    EngineMeasureRequest,
    EngineOutputs,
    EngineProfile,
    EngineProfileRequest,
    EngineRunRequest,
)
from khai.core.cv.schema.deploy import parse_engine_metadata, parse_engine_outputs, parse_engine_profile
from khai.core.cv.vocab import Module
from khai.core.errors import KhaiError
from khai.op import plugins
from khai_deploy.ops.commands import base
from khai_deploy.ops.commands.compile import compile_engines
from khai_deploy.ops.commands.measure import measure
from khai_deploy.ops.commands.profile_engine import profile_engine
from khai_deploy.ops.commands.run_engine import _file_names, run_engine

A100 = {"gpu": "NVIDIA A100 80GB PCIe", "compute_capability": "8.0", "memory_mb": 81920, "driver": "615.71.09",
        "cuda": "13.2", "tensorrt": "10.16.0.72", "arch": "x86_64", "platform": "discrete"}
CHECKPOINT = {"uri": "sha256:" + "5" * 64, "sha256": "5" * 64, "schema": "model-checkpoint"}


def _sha(content):
    return hashlib.sha256(content).hexdigest()


def _npy(value):
    buffer = io.BytesIO()
    np.save(buffer, value, allow_pickle=False)
    return buffer.getvalue()


def _write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content if isinstance(content, bytes) else json.dumps(content).encode())
    return path


def _handed(value, folder):
    """``value`` as a workflow engine hands it on: each file it names beside it (``folder``) by digest and URI."""
    if isinstance(value, dict):
        if value.keys() == {"path", "schema"}:
            path = folder / value["path"]
            return {"uri": path.as_uri(), "sha256": _sha(path.read_bytes()), "schema": value["schema"]}
        return {key: _handed(child, folder) for key, child in value.items()}
    return [_handed(child, folder) for child in value] if isinstance(value, list) else value


# --- Without a GPU -------------------------------------------------------------------------------------------------


def _method_for(module, **options):
    args = argparse.Namespace(**{"values": None, "params": None, "param": [], **options})
    return base.chosen_method(module, args)


def test_params_go_over_the_defaults_a_nested_one_key_by_key(tmp_path):
    shipped = method_params(Module.COMPILE, "tensorrt")
    assert _method_for(Module.COMPILE).params == shipped
    params = _write(tmp_path / "params.json", {"optimization_level": 1, "max_aux_streams": 4})
    changed = _method_for(Module.COMPILE, params=params, param=['optimization_level=5', 'batch={"opt": 2}'])
    assert changed.params == {**shipped, "optimization_level": 5, "max_aux_streams": 4,
                              "batch": {**shipped["batch"], "opt": 2}}
    assert _method_for(Module.BUILD_PLUGIN, param=["cxx_standard=c++20"]).params["cxx_standard"] == "c++20"


def test_params_go_over_the_values_file(tmp_path):
    values = {"options": {"methods": {"run_engine": {"name": "tensorrt", "params": {"warmup_runs": 7}}}}}
    path = _write(tmp_path / "values.json", values)
    assert _method_for(Module.RUN_ENGINE, values=path).params == {"warmup_runs": 7}
    assert _method_for(Module.RUN_ENGINE, values=path, param=["warmup_runs=0"]).params == {"warmup_runs": 0}


@pytest.mark.parametrize("text, reason", [("warmup_runs", "expected NAME=VALUE"), ("warmup=1", "warmup"),
                                          ("warmup_runs=many", "warmup_runs")])
def test_a_param_the_method_does_not_have_or_take_is_refused(text, reason):
    with pytest.raises(KhaiError, match=reason) as raised:
        _method_for(Module.RUN_ENGINE, param=[text])
    assert raised.value.code == "invalid_arguments"


@pytest.fixture
def asked(monkeypatch):
    """``asked(answer)``: a stand-in method; what the command asked it is in the dict it returns: ``request`` and
    ``files``, the content of each file by digest. ``answer(artifacts)`` is its result."""
    def install(answer):
        seen = {}

        class Method:
            def __init__(self, params):
                seen["params"] = params

            def run(self, request, context):
                seen["request"] = request
                seen["files"] = {path.name: path.read_bytes() for path in context.artifacts.inputs.iterdir()}
                return answer(context.artifacts)

        monkeypatch.setattr(base.registry, "get", lambda module, name: Method)
        return seen
    return install


def _put(artifacts, content, schema):
    return artifacts.put_stream(io.BytesIO(content), schema)


def _bare(value):
    """``value`` without its URIs: where a file is staged is not what is asked."""
    if isinstance(value, dict):
        return {key: _bare(child) for key, child in value.items() if key != "uri"}
    return [_bare(child) for child in value] if isinstance(value, list) else value


ONNX, DATA = b"onnx graph", b"external data"


def _export(folder):
    """An export's folder: ``graphs/ffs.onnx`` with external data, and ``export.json``."""
    def entry(path, content):
        _write(folder / path, content)
        return {"path": path, "sha256": _sha(content), "size_bytes": len(content)}

    tensor = {"dtype": "float32", "shape": [1, 3]}
    _write(folder / "export.json", {
        "schema": "khai.export.v1", "model": "ffs", "format": "onnx", "opset_version": 17, "batch_size": 1,
        "source": "5" * 64, "producer": {"package": "khai-pytorch", "version": "0"},
        "graphs": [{"name": "ffs", "file": entry("graphs/ffs.onnx", ONNX),
                    "external_data": [entry("graphs/ffs.data", DATA)],
                    "inputs": [{"name": "x", **tensor}], "outputs": [{"name": "y", **tensor}]}],
        "quantization": None, "validation": {"onnx_checker": True}})
    return folder


def _compiled(artifacts):
    """A ``Compiled`` of one engine with a plugin library and a timing cache."""
    engine = {"graph": "ffs", "engine": _put(artifacts, b"engine", "model-trt-engine"),
              "metadata": _put(artifacts, b'{"model": "ffs"}', "model-engine-metadata")}
    return {"schema_version": 1, "engines": [engine], "checkpoint": CHECKPOINT, "precision": "fp32", "hardware": A100,
            "timing_cache": _put(artifacts, b"cache", "trt-timing-cache"),
            "plugins": [_put(artifacts, b"library", "trt-plugin-library")], "provenance": {}}


def test_compile_asks_the_same_of_an_exports_folder_its_metadata_and_its_result_document(asked, tmp_path):
    folder, seen = _export(tmp_path / "export"), asked(_compiled)
    files = {"metadata": "export.json", "files": ["graphs/ffs.onnx", "graphs/ffs.data"]}
    named = {"metadata": {"path": files["metadata"], "schema": "model-export-metadata"},
             "files": [{"path": path, "schema": schema} for path, schema in
                       zip(files["files"], ("model-onnx", "model-onnx-data"))]}
    document = {"schema_version": 1, **named, "provenance": {}}
    beside, handed = _write(folder / "exported.json", document), tmp_path / "handed.json"
    _write(handed, _handed(document, folder))
    requests = []
    for given in (folder, folder / "export.json", beside, handed):
        compile_engines(["--exported", str(given), "--output", str(tmp_path / "out")])
        CompileRequest.check(seen["request"])
        assert {ONNX, DATA} < set(seen["files"].values())
        requests.append(_bare(seen["request"]))
    assert requests[0]["model"] == "ffs" and requests[0]["deployment"] == {"device": "local", "runtime": "trt"}
    assert requests == [requests[0]] * 4


def test_compiles_options_go_into_the_request_and_over_a_given_one(asked, tmp_path):
    folder, seen = _export(tmp_path / "export"), asked(_compiled)
    library, cache = _write(tmp_path / "libplugins.so", b"library"), _write(tmp_path / "cache", b"cache")
    deployment = _write(tmp_path / "deployment.json", {"device": "thor", "runtime": "trt", "batch": 1})
    options = ["--plugins", str(library), "--graphs", "ffs", "--timing-cache", str(cache),
               "--deployment", str(deployment), "--output", str(tmp_path / "out")]
    compile_engines(["--exported", str(folder), *options])
    first = seen["request"]
    assert first["plugins"][0]["sha256"] == _sha(b"library") and first["timing_cache"]["sha256"] == _sha(b"cache")
    assert first["graphs"] == ["ffs"] and first["deployment"]["device"] == "thor"
    other = {**_handed(json.loads(json.dumps(first)), folder), "graphs": ["other"], "plugins": [], "timing_cache": None}
    for name in ("metadata", "files"):  # the staged files are gone with the first command: name the export's own
        references = other["exported"][name] if name == "files" else [other["exported"][name]]
        for reference, path in zip(references, ["export.json"] if name == "metadata" else
                                   ["graphs/ffs.onnx", "graphs/ffs.data"]):
            reference["uri"] = (folder / path).as_uri()
    compile_engines(["--request", str(_write(tmp_path / "request.json", other)), *options])
    assert _bare(seen["request"]) == _bare(first)
    compile_engines(["--exported", str(folder), "--plugins", "--output", str(tmp_path / "out")])
    assert "plugins" not in seen["request"]  # a step without plugins leaves the option empty


@pytest.mark.parametrize("change, reason", [
    (lambda folder: (folder / "graphs" / "ffs.data").unlink(), "ffs.data is not a file here"),
    (lambda folder: _write(folder / "export.json", {"schema": "khai.export.v1"}), "--exported"),
    (lambda folder: _write(folder / "export.json", {"files": []}), "neither an export.json nor"),
    (lambda folder: _write(folder / "export.json", {"metadata": {"path": "graphs/ffs.onnx", "schema": "x"}}),
     "--exported"),
])
def test_an_export_that_is_not_all_there_is_refused(asked, tmp_path, capsys, change, reason):
    asked(_compiled)
    change(_export(tmp_path / "export"))
    with pytest.raises(SystemExit) as raised:
        compile_engines(["--exported", str(tmp_path / "export"), "--output", str(tmp_path / "out")])
    assert raised.value.code == Exit.USAGE and reason in capsys.readouterr().err.splitlines()[-1]


def test_a_deployment_that_is_not_built_exits_as_the_job_does(tmp_path, capsys):
    deployment = _write(tmp_path / "deployment.json", {"device": "local", "runtime": "ort"})
    with pytest.raises(SystemExit) as raised:
        compile_engines(["--exported", str(_export(tmp_path / "export")), "--deployment", str(deployment),
                         "--output", str(tmp_path / "out")])
    assert raised.value.code == Exit.NOT_IMPLEMENTED
    assert capsys.readouterr().err.splitlines()[-1].startswith("not_implemented: ")


def test_run_engine_takes_what_compile_wrote_and_samples_as_folders_or_a_list(asked, tmp_path):
    out = tmp_path / "compile"
    asked(_compiled)
    compile_engines(["--exported", str(_export(tmp_path / "export")), "--output", str(out)])
    report = json.loads((out / "compile.json").read_text())
    assert report["engines"] == [{"graph": "ffs", "engine": {"path": "ffs.engine", "schema": "model-trt-engine"},
                                  "metadata": {"path": "ffs.engine.json", "schema": "model-engine-metadata"}}]
    assert report["checkpoint"] == CHECKPOINT  # named, never read: it need not be here
    assert (out / report["plugins"][0]["path"]).read_bytes() == b"library"
    Compiled.check(_handed(report, out))

    def answer(artifacts):
        tensors = [{"name": name, "dtype": "float32", "shape": [1],
                    "file": _put(artifacts, name.encode(), "model-output-tensor")}
                   for name in ("disparity", "/head/confidence")]
        manifest = {"schema": "khai.engine-outputs.v1", "model": "ffs", "graph": "ffs", "engine": "e" * 64,
                    "hardware": A100, "samples": [{"id": name, "outputs": tensors} for name in ("a", "b")],
                    "producer": {"package": "khai-deploy", "version": "0"}}
        return {"schema_version": 1, "graph": "ffs", "outputs": artifacts.put_json(manifest, "model-engine-outputs"),
                "samples": 2, "checkpoint": CHECKPOINT, "hardware": A100, "provenance": {}}

    seen, samples = asked(answer), tmp_path / "samples"
    for name in ("b", "a"):
        _write(samples / name / "left.image.npy", f"left {name}".encode())
        _write(samples / name / "right.npy", b"right")
    listed = _write(samples / "samples.json", [
        {"id": name, "inputs": {side: {"path": f"{name}/{side}.npy", "schema": "model-input-tensor"}
                                for side in ("left.image", "right")}} for name in ("a", "b")])
    handed = _write(tmp_path / "handed.json", _handed(report, out))
    requests, run = [], tmp_path / "run"
    for compiled, given in ((out, samples), (out / "compile.json", listed), (handed, samples)):
        run_engine(["--compiled", str(compiled), "--samples", str(given), "--graph", "ffs", "--output", str(run)])
        EngineRunRequest.check(seen["request"])
        requests.append(_bare(seen["request"]))
    assert requests == [requests[0]] * 3 and requests[0]["model"] == "ffs"
    assert [sample["id"] for sample in requests[0]["samples"]] == ["a", "b"]
    assert _sha(b"library") in seen["files"]  # the plugin library comes with the engines

    result = json.loads((run / "run_engine.json").read_text())
    assert result["outputs"] == {"path": "outputs.json", "schema": "model-engine-outputs"}
    EngineOutputs.check(_handed(result, run))
    manifest = json.loads((run / "outputs.json").read_text())
    parse_engine_outputs(_handed(manifest, run))
    assert [tensor["file"]["path"] for tensor in manifest["samples"][1]["outputs"]] == [
        "outputs/b/disparity.npy", "outputs/b/_head_confidence.npy"]
    assert (run / "outputs/b/_head_confidence.npy").read_bytes() == b"/head/confidence"


def _measured(holds):
    return {"schema_version": 1, "holds": holds, "method": "trt_latency", "checkpoint": CHECKPOINT,
            "measured": {"latency_ms": 30.75, "graphs": {"ffs": {"latency_ms": 30.75}}}}


def test_measure_takes_what_compile_wrote_and_its_options_go_over_a_request(asked, tmp_path, capsys):
    out, checked = tmp_path / "compile", tmp_path / "check"
    asked(_compiled)
    compile_engines(["--exported", str(_export(tmp_path / "export")), "--output", str(out)])
    seen = asked(lambda artifacts: _measured(False))
    measure(["--compiled", str(out), "--output", str(checked)])
    first = EngineMeasureRequest.check(seen["request"]) and _bare(seen["request"])
    assert first["model"] == "ffs" and first["deployment"] == {"device": "local", "runtime": "trt"}
    assert "guards" not in first and _sha(b"library") in seen["files"]
    capsys.readouterr()

    guards = [{"task": "system", "metric": "latency_ms", "max": 33.0}]
    options = ["--guards", str(_write(tmp_path / "guards.json", guards)), "--graphs", "ffs",
               "--deployment", str(_write(tmp_path / "deployment.json", {"device": "thor", "runtime": "trt"})),
               "--param", "timed_runs=7", "--output", str(checked)]
    handed = _handed(json.loads((out / "compile.json").read_text()), out)
    request = _write(tmp_path / "request.json", {**first, "compiled": handed, "graphs": ["other"]})
    measure(["--request", str(request), *options])  # a guard that does not hold is a result, not a failure
    EngineMeasureRequest.check(seen["request"])
    assert _bare(seen["request"]) == {**first, "guards": guards, "graphs": ["ffs"],
                                      "deployment": {"device": "thor", "runtime": "trt"}}
    assert seen["params"]["timed_runs"] == 7 and seen["params"]["warmup_runs"] == 10
    assert json.loads(capsys.readouterr().out) == json.loads((checked / "measure.json").read_text()) == _measured(False)


@pytest.mark.parametrize("arguments, code, reason", [
    (["--guards", "{folder}/empty.json"], Exit.USAGE, "--guards"),
    (["--compiled", "{folder}/none"], Exit.USAGE, "--compiled"),
    (["--param", "use_samples=true"], Exit.NOT_IMPLEMENTED, "not_implemented: "),
    (["--graphs", "other"], Exit.USAGE, "no engine for graph other"),
])
def test_measure_says_what_is_wrong(asked, tmp_path, capsys, monkeypatch, arguments, code, reason):
    asked(_compiled)
    compile_engines(["--exported", str(_export(tmp_path / "export")), "--output", str(tmp_path / "compile")])
    monkeypatch.undo()  # measure's own method answers
    _write(tmp_path / "empty.json", {})
    with pytest.raises(SystemExit) as raised:
        measure(["--compiled", str(tmp_path / "compile"), "--output", str(tmp_path / "out"),
                 *(text.format(folder=tmp_path) for text in arguments)])
    assert raised.value.code == code and reason in capsys.readouterr().err.splitlines()[-1]
    assert not (tmp_path / "out").exists()


def test_profile_engine_takes_what_compile_wrote_and_writes_the_profile_and_the_trace(asked, tmp_path, capsys):
    out, profiled = tmp_path / "compile", tmp_path / "profile"
    asked(_compiled)
    compile_engines(["--exported", str(_export(tmp_path / "export")), "--output", str(out)])
    layer = {"name": "conv", "ms": 1.5, "share": 1.0, "launches": 1.0}

    def answer(artifacts):
        return {"schema_version": 1, "graph": "ffs", "slowest_layers": [layer],
                "totals": {"batch": 1, "runs": 5, "gpu_ms": 1.5, "span_ms": 1.6, "launches": 1.0,
                           "unattributed_ms": 0.0},
                "profile": _put(artifacts, b'{"layers": []}', "model-engine-profile"),
                "trace": _put(artifacts, b"report", "profiler-trace"), "checkpoint": CHECKPOINT, "hardware": A100,
                "gpu_state": {}, "provenance": {}}

    seen, stages = asked(answer), [{"stage": "feature", "nodes": ["/feature/*"]}]
    capsys.readouterr()
    profile_engine(["--compiled", str(out), "--graph", "ffs", "--stages", str(_write(tmp_path / "stages.json", stages)),
                    "--param", "profiled_runs=5", "--output", str(profiled)])
    asked_for = EngineProfileRequest.check(seen["request"])
    assert (asked_for["graph"], asked_for["stages"], asked_for["model"]) == ("ffs", stages, "ffs")
    assert seen["params"]["profiled_runs"] == 5 and _sha(b"library") in seen["files"]
    result = json.loads((profiled / "profile_engine.json").read_text())
    assert result == json.loads(capsys.readouterr().out)
    assert result["profile"]["path"] == "profile.json" and result["trace"]["path"] == "trace.nsys-rep"
    EngineProfile.check(_handed(result, profiled))
    assert (profiled / "trace.nsys-rep").read_bytes() == b"report"

    with pytest.raises(SystemExit) as raised:
        profile_engine(["--compiled", str(out), "--stages", str(_write(tmp_path / "wrong.json", {})),
                        "--output", str(profiled)])
    assert raised.value.code == Exit.USAGE and "not a JSON list" in capsys.readouterr().err.splitlines()[-1]


def test_output_tensors_never_share_a_file():
    assert _file_names(["disparity", "a/b"]) == ["disparity.npy", "a_b.npy"]
    assert _file_names(["a/b", "a_b"]) == ["0_a_b.npy", "1_a_b.npy"]
    assert _file_names([".."]) == ["0_.npy"]


@pytest.mark.parametrize("arguments, reason", [
    (["--compiled", "{folder}", "--samples", "{folder}"], "compile.json"),
    (["--compiled", "{folder}/empty.json", "--samples", "{folder}"], "Invalid compile result"),
    (["--compiled", "{folder}/empty.json"], "--compiled needs --samples"),
    (["--request", "{folder}/empty.json", "--samples", "{folder}"], "no <sample>/<input>.npy files"),
    (["--request", "{folder}/empty.json", "--samples", "{folder}/empty.json"], "not a JSON list"),
])
def test_run_engine_says_what_is_missing(tmp_path, capsys, arguments, reason):
    _write(tmp_path / "empty.json", {})
    with pytest.raises(SystemExit) as raised:
        run_engine([*(text.format(folder=tmp_path) for text in arguments), "--output", str(tmp_path / "out")])
    assert raised.value.code == Exit.USAGE and reason in capsys.readouterr().err.splitlines()[-1]


def test_a_staged_file_is_linked_and_the_original_is_never_touched(tmp_path):
    source = _write(tmp_path / "source" / "file", b"content")
    link = tmp_path / "link"
    link.symlink_to("source/file")
    artifacts = base.JobArtifacts(tmp_path / "inputs", tmp_path / "outputs")
    reference = base.staged_file(link, "json.v1", artifacts)
    assert artifacts.path(reference).samefile(source) and not artifacts.path(reference).is_symlink()
    artifacts.path(reference).unlink()
    assert source.read_bytes() == b"content"


# --- On the GPU ----------------------------------------------------------------------------------------------------


def _khai_op(*arguments, code=Exit.SUCCEEDED):
    done = subprocess.run([str(Path(sys.executable).with_name("khai-op")), *map(str, arguments)], capture_output=True,
                          text=True, check=False, env={**os.environ, plugins.KHAI_STACK_ENV: "deploy"})
    assert done.returncode == code, done.stderr
    return json.loads(done.stdout) if code == Exit.SUCCEEDED else done.stderr.splitlines()[-1]


@pytest.mark.gpu
def test_the_commands_build_a_plugin_compile_with_it_then_run_time_and_profile_the_engine(graphs, jobs, tmp_path):
    source = Path(__file__).parent / "data" / "khai_scale_plugin.cu"
    export = jobs.plugin_export(graphs)
    for name, content in export.files.items():
        _write(tmp_path / "export" / name, content)
    _write(tmp_path / "export" / "export.json", export.document)
    x = {name: np.random.default_rng(seed).standard_normal((batch, 16)).astype(np.float16)
         for name, seed, batch in (("one", 1, 1), ("three", 2, 3))}
    for name, value in x.items():
        _write(tmp_path / "samples" / name / "x.npy", _npy(value))
    batch = '{"min": 1, "opt": 2, "max": 4}'
    build, out, run = tmp_path / "build", tmp_path / "compile", tmp_path / "run"

    _khai_op("build_plugin", "--sources", source, "--output", build)
    compiled = _khai_op("compile", "--exported", tmp_path / "export", "--plugins", build / "libplugins.so",
                        "--param", "workspace_mb=256", "--param", f"batch={batch}", "--param", "max_aux_streams=0",
                        "--output", out)
    assert compiled == json.loads((out / "compile.json").read_text())
    Compiled.check(_handed(compiled, out))
    metadata = parse_engine_metadata(json.loads((out / "scale.engine.json").read_text()))
    assert metadata.layers.plugins == {"KhaiScale": 1} and metadata.build.max_aux_streams == 0
    assert metadata.engine.sha256 == _sha((out / "scale.engine").read_bytes())
    handed = _write(tmp_path / "handed.json", _handed(compiled, out))
    for given in (out, handed):
        ran = _khai_op("run_engine", "--compiled", given, "--samples", tmp_path / "samples", "--output", run)
        EngineOutputs.check(_handed(ran, run))
        manifest = json.loads((run / "outputs.json").read_text())
        assert [sample["id"] for sample in manifest["samples"]] == ["one", "three"]
        for sample in manifest["samples"]:
            y = np.load(run / sample["outputs"][0]["file"]["path"], allow_pickle=False)
            np.testing.assert_allclose(y, 2 * x[sample["id"]], rtol=1e-3)

    guards = _write(tmp_path / "guards.json", [{"task": "system", "metric": "latency_ms", "max": 1e-6}])
    for given, limits, holds in ((out, (), True), (handed, ("--guards", guards), False)):
        check = _khai_op("measure", "--compiled", given, *limits, "--param", "timed_runs=10", "--param", "batch=3",
                         "--output", tmp_path / "check")
        DeploymentCheck.check(check)
        assert check == json.loads((tmp_path / "check" / "measure.json").read_text()) and check["holds"] is holds
        assert (check["target"]["runs"], check["target"]["batch"]) == (10, 3)
        assert set(check["measured"]["graphs"]) == {"scale"} and check["measured"]["latency_ms"] > 0

    stages = _write(tmp_path / "stages.json", [{"stage": "all", "nodes": ["*"]}])
    result = _khai_op("profile_engine", "--compiled", handed, "--stages", stages, "--param", "profiled_runs=5",
                      "--param", "batch=3", "--output", tmp_path / "profile")
    EngineProfile.check(_handed(result, tmp_path / "profile"))
    profile = parse_engine_profile(json.loads((tmp_path / "profile" / "profile.json").read_text()))
    assert profile.engine == metadata.engine.sha256 and profile.totals.batch == 3
    assert [layer.stage for layer in profile.layers if layer.plugin == "KhaiScale"] == ["all"]
    assert (tmp_path / "profile" / "trace.nsys-rep").stat().st_size > 0

    without = _write(out / "without.json", {**compiled, "plugins": []})
    reason = _khai_op("run_engine", "--compiled", without, "--samples", tmp_path / "samples", "--output", run,
                      code=Exit.USAGE)
    assert reason.startswith("invalid_arguments: the engine of graph scale needs plugin library")
    reason = _khai_op("compile", "--exported", tmp_path / "export", "--output", tmp_path / "none", code=Exit.USAGE)
    assert reason.startswith("invalid_arguments: TensorRT cannot parse plugin.onnx")
    assert not (tmp_path / "none").exists()
