# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``build_plugin.nvcc``: PluginBuildRequest -> PluginBuild, as a Job and as ``khai-op build_plugin``.

Without a GPU: the request is refused typed before nvcc runs; nvcc's command line, its errors and its time limit,
against a stand-in nvcc; what the command stages from ``--sources``, ``--request`` and its macros. On the GPU (``make
image-test``): a Job and a command build the same source tree (two plugins, a header in a folder of its own, a macro);
the library is one ``compile`` takes and its engine computes what the source says; sources that do not compile, do not
link, register nothing, or register a plugin TensorRT has are refused with the reason.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from khai.core.cv.container import RESULT_FILE, Exit
from khai.core.cv.defaults import method_params
from khai.core.cv.schema.components import PluginBuild
from khai.core.cv.vocab import Module
from khai.core.errors import KhaiError
from khai.op import cli, plugins, registry
from khai.op.jobs.jobs import JobArtifacts, JobContext
from khai_deploy.ops.commands import base
from khai_deploy.ops.commands.build_plugin import build_plugin
from khai_deploy.ops.cuda import nvcc

PARAMS = method_params(Module.BUILD_PLUGIN, "nvcc")
SCALE = (Path(__file__).parent / "data" / "khai_scale_plugin.cu").read_text()
LOG_SCHEMA = "model-operation.log"


def _ref(sha, schema="trt-plugin-source"):
    return {"uri": f"file://{sha}", "sha256": sha, "schema": schema}


def _plugin(name, code=SCALE):
    """The KhaiScale source as a plugin of another name, in a namespace of its own."""
    return code.replace("KhaiScale", name).replace("khai_check", f"check_{name.lower()}")


def _tree():
    """A source tree: two plugins, KhaiTwin (its arithmetic from a header in another folder, on only with a macro) and
    KhaiOther."""
    twin = _plugin("KhaiTwin").replace("#include <NvInfer.h>", '#include <NvInfer.h>\n#include "ops/twice.cuh"')
    return {
        "src/twin.cu": twin.replace("x[i] + x[i]", "twice(x[i])"),
        "src/other.cu": _plugin("KhaiOther"),
        "ops/twice.cuh": "#ifndef KHAI_TWICE\n#error set KHAI_TWICE\n#endif\n"
                         "template <typename T> __device__ T twice(T x) { return x + x; }\n",
    }


def _write(folder, tree):
    for path, text in tree.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_text(text)
    return folder


def _request(inputs, put, tree, **fields):
    sources = [{"path": path, "file": put(inputs, text.encode(), "trt-plugin-source")} for path, text in tree.items()]
    return {"schema_version": 1, "sources": sources, **fields}


@pytest.fixture
def context(tmp_path):
    folder = tmp_path / "job"
    (folder / "workspace").mkdir(parents=True)
    return JobContext(JobArtifacts(folder / "inputs", folder / "outputs"), folder / "workspace")


def _refused(code, match, request, context, **params):
    with pytest.raises(KhaiError, match=match) as raised:
        registry.get(Module.BUILD_PLUGIN, "nvcc")({**PARAMS, **params}).run(request, context)
    assert raised.value.code == code
    return str(raised.value)


# --- Without a GPU -------------------------------------------------------------------------------------------------


def test_a_request_is_refused_before_nvcc_runs(jobs, context):
    request = _request(context.artifacts.inputs, jobs.put, {"a.cu": "int a;"})
    _refused("invalid_arguments", "inside a Job", request, None)
    _refused("invalid_arguments", "plugin build request", {**request, "sources": []}, context)
    missing = {**request, "sources": [{"path": "a.cu", "file": _ref("8" * 64)}]}
    _refused("invalid_arguments", "source a.cu is not staged", missing, context)
    (context.artifacts.inputs / request["sources"][0]["file"]["sha256"]).write_text("int b;")
    _refused("checksum_mismatch", "source a.cu", request, context)


@pytest.fixture
def stand_in(tmp_path, monkeypatch):
    """``stand_in(script)``: an nvcc on PATH that is a shell script."""
    def install(script):
        folder = tmp_path / "bin"
        folder.mkdir(exist_ok=True)
        (folder / "nvcc").write_text(f"#!/bin/sh\n{script}\n")
        (folder / "nvcc").chmod(0o755)
        monkeypatch.setenv("PATH", f"{folder}:{os.environ['PATH']}")
    return install


def _library(tmp_path, **params):
    return nvcc.shared_library(["src/a.cu"], tmp_path / "lib.so", folder=tmp_path, include=[Path("/trt")],
                               libraries=["nvinfer"], compute_capability="11.0", params={**PARAMS, **params},
                               defines={"A": 1, "B": ""})


def test_nvcc_is_asked_for_this_gpu_alone_and_the_log_starts_with_the_command(stand_in, tmp_path):
    stand_in('echo "in $PWD, temporary files in $TMPDIR"')
    command, where = _library(tmp_path, cxx_standard="c++20").splitlines()
    assert command.startswith(f"$ {tmp_path / 'bin' / 'nvcc'} -std=c++20 -O3 ")
    assert " -gencode arch=compute_110,code=sm_110 " in command
    assert command.endswith(f" -I. -I/trt -DA=1 -DB= src/a.cu -lnvinfer -o {tmp_path / 'lib.so'}")
    assert where == f"in {tmp_path}, temporary files in {tmp_path}"


@pytest.mark.parametrize("script, quoted", [
    ("echo 'a.cu(3): warning #1: x'; echo 'a.cu(4): error: y'; echo '1 error detected'; exit 2",
     "nvcc exit code 2):\na.cu(4): error: y\n1 error detected"),
    ("echo first; echo last; exit 1", "nvcc exit code 1):\nfirst\nlast"),
    ("exit 1", "nvcc wrote nothing"),
])
def test_sources_that_do_not_build_are_refused_with_the_compilers_errors(stand_in, tmp_path, caplog, script, quoted):
    stand_in(script)
    with pytest.raises(KhaiError) as raised:
        _library(tmp_path)
    assert raised.value.code == "invalid_arguments" and str(raised.value).endswith(quoted)
    assert "-DA=1" in caplog.text  # the whole log is in the Job's log


def test_a_compiler_that_does_not_finish_is_stopped_with_its_children(stand_in, tmp_path):
    stand_in(f"echo started; (sleep 3; touch {tmp_path / 'survived'}) & wait")
    started = time.monotonic()
    with pytest.raises(KhaiError, match="did not finish within 1 s") as raised:
        _library(tmp_path, timeout_s=1)
    assert raised.value.code == "op_failed" and time.monotonic() - started < 2.5
    time.sleep(2.5)
    assert not (tmp_path / "survived").exists()


def test_without_nvcc_the_op_is_not_available(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(KhaiError, match="nvcc is not installed") as raised:
        _library(tmp_path)
    assert raised.value.code == "not_available"


@pytest.fixture
def asked(monkeypatch):
    """What the command asks the method for: ``{"request", "params", "sources": {path: text}}``. The stand-in method
    answers with a library ``b"library"`` and a log ``b"log"``."""
    seen = {}

    class Method:
        def __init__(self, params):
            seen["params"] = dict(params)

        def run(self, request, context):
            seen["request"] = request
            seen["sources"] = {source["path"]: context.artifacts.path(source["file"]).read_text()
                               for source in request["sources"]}
            files = {}
            for key, schema in (("library", "trt-plugin-library"), ("log", LOG_SCHEMA)):
                (context.workspace / key).write_bytes(key.encode())
                files[key] = context.artifacts.put_file(context.workspace / key, schema)
            return {"schema_version": 1, **files, "plugins": [{"name": "P", "version": "1"}]}

    monkeypatch.setattr(base.registry, "get", lambda module, name: Method)
    return seen


@pytest.fixture
def umask():
    """The usual umask, whatever this machine's is."""
    before = os.umask(0o022)
    yield
    os.umask(before)


def test_the_command_takes_folders_and_files_and_writes_its_results_under_fixed_names(asked, tmp_path, capsys, umask):
    folder = _write(tmp_path / "tree", {"src/a.cu": "a", "b.cuh": "b", ".git/config": "no", "src/.a.swp": "no"})
    _write(tmp_path, {"c.cu": "c", "defines.json": '{"X": 1, "Y": "2"}'})
    output = tmp_path / "out" / "new"
    build_plugin(["--sources", str(folder), str(tmp_path / "c.cu"),
                           "--defines", str(tmp_path / "defines.json"), "--define", "Y=3",
                           "--define", "Z", "--define", "E=", "--output", str(output)])
    assert asked["sources"] == {"b.cuh": "b", "src/a.cu": "a", "c.cu": "c"}
    assert asked["request"]["defines"] == {"X": 1, "Y": "3", "Z": "1", "E": ""}
    assert asked["params"] == PARAMS
    assert sorted(path.name for path in output.iterdir()) == ["build.json", "build.log", "libplugins.so"]
    assert {path.stat().st_mode & 0o777 for path in output.iterdir()} == {0o644}  # the reader may be another account
    assert (output / "libplugins.so").read_bytes() == b"library" and (output / "build.log").read_bytes() == b"log"
    report = json.loads((output / "build.json").read_text())
    assert report == json.loads(capsys.readouterr().out)
    assert report["library"] == {"path": "libplugins.so", "schema": "trt-plugin-library"}
    assert report["log"] == {"path": "build.log", "schema": LOG_SCHEMA}


def _request_file(folder, text="a", sha256=None, name="a file.cu"):
    source = _write(folder, {name: text}) / name
    reference = {"uri": source.as_uri(), "sha256": sha256 or hashlib.sha256(text.encode()).hexdigest(),
                 "schema": "trt-plugin-source"}
    request = {"schema_version": 1, "sources": [{"path": "src/a.cu", "file": reference}], "defines": {"X": 1, "Y": 1}}
    (folder / "request.json").write_text(json.dumps(request))
    return folder / "request.json"


def test_the_command_takes_a_request_whose_files_are_where_their_uris_say(asked, tmp_path):
    params = {**PARAMS, "optimization_level": 1}
    values = _write(tmp_path, {"values.json": json.dumps(
        {"options": {"methods": {"build_plugin": {"name": "nvcc", "params": params}}}})}) / "values.json"
    build_plugin(["--request", str(_request_file(tmp_path)), "--define", "Y=2", "--values", str(values),
                           "--output", str(tmp_path / "out")])
    assert asked["sources"] == {"src/a.cu": "a"} and asked["params"] == params
    assert asked["request"]["defines"] == {"X": 1, "Y": "2"}


@pytest.mark.parametrize("arguments, code, reason", [
    (lambda folder: ["--sources", str(folder / "none.cu")], Exit.USAGE, "no such file or folder"),
    (lambda folder: ["--request", str(folder / "none.json")], Exit.USAGE, "--request"),
    (lambda folder: ["--request", str(_write(folder, {"r.json": "[]"}) / "r.json")], Exit.USAGE, "not a JSON object"),
    (lambda folder: ["--request", str(_write(folder, {"r.json": '{"defines": [1]}'}) / "r.json"), "--define", "A"],
     Exit.USAGE, "defines: not an object"),
    (lambda folder: ["--request", str(_request_file(folder, sha256="0" * 64))], Exit.FAILED, "checksum_mismatch"),
    (lambda folder: ["--sources", str(_write(folder, {"a.cu": "a"}) / "a.cu"), "--values",
                     str(_write(folder, {"v.json": "{}"}) / "v.json")], Exit.USAGE, "options.methods.build_plugin"),
])
def test_a_command_that_fails_says_why_last_and_exits_as_the_job_does(asked, tmp_path, capsys, arguments, code, reason):
    with pytest.raises(SystemExit) as raised:
        build_plugin([*arguments(tmp_path), "--output", str(tmp_path / "out")])
    assert raised.value.code == code
    assert reason in capsys.readouterr().err.splitlines()[-1]
    assert not (tmp_path / "out").exists()


def test_a_request_document_that_is_not_one_is_refused_by_the_op(tmp_path, capsys):
    request = _write(tmp_path, {"r.json": '{"schema_version": 1, "sources": 1}'}) / "r.json"
    with pytest.raises(SystemExit) as raised:
        build_plugin(["--request", str(request), "--output", str(tmp_path / "out")])
    assert raised.value.code == Exit.USAGE
    assert "Invalid plugin build request: sources" in capsys.readouterr().err.splitlines()[-1]


def test_khai_op_offers_the_command_of_the_deploy_stack(monkeypatch, capsys):
    monkeypatch.setenv(plugins.KHAI_STACK_ENV, "deploy")
    plugins.reset()
    try:
        with pytest.raises(SystemExit) as raised:
            cli.main(["build_plugin", "--help"])
    finally:
        plugins.reset()
    assert raised.value.code == 0 and "khai-op build_plugin" in capsys.readouterr().out


# --- On the GPU ----------------------------------------------------------------------------------------------------

TREE_PLUGINS = {("KhaiTwin", "1", ""), ("KhaiOther", "1", "")}


def _names(plugins_):
    return {(plugin.name, plugin.version, plugin.namespace) for plugin in plugins_}


def _compile(library, graphs, jobs, folder):
    """The plugin graph with a KhaiTwin node, compiled with ``library`` loaded; the serialized engine."""
    context = JobContext(JobArtifacts(folder / "inputs", folder / "outputs"), folder / "workspace")
    context.workspace.mkdir(parents=True)
    request = {"schema_version": 1, "model": "tiny",
               "exported": jobs.plugin_export(graphs, "KhaiTwin").stage(folder / "inputs"),
               "deployment": {"device": "local", "runtime": "trt"},
               "plugins": [jobs.put(folder / "inputs", library, "trt-plugin-library")]}
    params = {**method_params(Module.COMPILE, "tensorrt"), "workspace_mb": 256,
              "batch": {"min": 1, "opt": 4, "max": 8}}
    result = registry.get(Module.COMPILE, "tensorrt")(params).run(request, context)
    return context.artifacts.path(result["engines"][0]["engine"]).read_bytes()


@pytest.mark.gpu
def test_a_job_builds_a_library_that_compile_takes_and_whose_engine_computes_it(graphs, jobs, engine_run, tmp_path):
    methods = {"build_plugin": {"name": "nvcc", "params": PARAMS}}
    paths, code = jobs.run_job(tmp_path / "khai", "build_1", "build_plugin", "student.build-plugin", methods,
                               lambda inputs: _request(inputs, jobs.put, _tree(), defines={"KHAI_TWICE": 1}))
    answer = json.loads((paths.outputs / RESULT_FILE).read_text())
    assert code == Exit.SUCCEEDED, answer
    built = PluginBuild.parse(json.loads((paths.outputs / answer["report"]).read_text()))
    assert _names(built.plugins) == TREE_PLUGINS
    assert built.provenance["defines"] == {"KHAI_TWICE": 1} and built.provenance["nvcc"][0].isdigit()
    log = (paths.outputs / "objects" / built.log.sha256).read_text()
    assert "registers" in log and "khai_scale_kernel" in log
    library = (paths.outputs / "objects" / built.library.sha256).read_bytes()
    x = np.random.default_rng(9).standard_normal((4, 16)).astype(np.float16)
    engine = _compile(library, graphs, jobs, tmp_path / "compile")
    np.testing.assert_allclose(engine_run(engine, {"x": x})["y"], 2 * x, rtol=1e-3)


@pytest.mark.gpu
def test_the_command_builds_the_same_tree(graphs, tmp_path):
    folder, output = _write(tmp_path / "tree", _tree()), tmp_path / "out"
    command = [str(Path(sys.executable).with_name("khai-op")), "build_plugin", "--sources", str(folder),
               "--output", str(output)]
    environment = {**os.environ, plugins.KHAI_STACK_ENV: "deploy"}
    refused = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    assert refused.returncode == Exit.USAGE and "set KHAI_TWICE" in refused.stderr, refused.stderr
    assert not output.exists()
    done = subprocess.run([*command, "--define", "KHAI_TWICE"], env=environment, capture_output=True, text=True,
                          check=False)
    assert done.returncode == Exit.SUCCEEDED, done.stderr
    report = json.loads((output / "build.json").read_text())
    assert report == json.loads(done.stdout)
    assert {(plugin["name"], plugin["version"], plugin["namespace"]) for plugin in report["plugins"]} == TREE_PLUGINS
    assert (output / "libplugins.so").read_bytes().startswith(b"\x7fELF")
    # as a store reads the report back, each named file by its digest: the document a Job gives
    stored = {key: _ref(hashlib.sha256((output / report[key]["path"]).read_bytes()).hexdigest(), report[key]["schema"])
              for key in ("library", "log")}
    PluginBuild.check({**report, **stored})


NO_PLUGIN = "extern \"C\" int khai_nothing() { return 0; }\n"


@pytest.mark.gpu
@pytest.mark.parametrize("source, reason", [
    (SCALE.replace("int n = 1;", "int n = one;"), r"nvcc exit code \d+\):\na.cu.*error.*\"one\" is undefined"),
    (SCALE.replace("KhaiScale() = default;", "KhaiScale();"), r"undefined reference to .*KhaiScale::KhaiScale\(\)"),
    (NO_PLUGIN, "registers no TensorRT plugin"),
    (SCALE.replace('"KhaiScale"', '"ROIAlign_TRT"').replace('kVersion = "1"', 'kVersion = "2"'),
     "ROIAlign_TRT v2 .already registered by TensorRT's plugin library"),
    (NO_PLUGIN + "#include <cstdlib>\nstruct Crash { Crash() { abort(); } } crash;\n", "cannot be loaded"),
])
def test_a_library_that_does_not_build_or_register_a_new_plugin_is_refused(graphs, jobs, context, source, reason):
    _refused("invalid_arguments", reason, _request(context.artifacts.inputs, jobs.put, {"a.cu": source}), context)
    assert not context.artifacts.root.exists()  # nothing is handed on


@pytest.mark.gpu
def test_what_a_library_prints_while_it_loads_does_not_hide_its_plugins(graphs, jobs, context):
    source = "#include <cstdio>\n" + _plugin("KhaiLoud") + 'struct Loud { Loud() { printf("[loud]"); } } loud;\n'
    request = _request(context.artifacts.inputs, jobs.put, {"a.cu": source})
    result = registry.get(Module.BUILD_PLUGIN, "nvcc")(PARAMS).run(request, context)
    assert [plugin["name"] for plugin in result["plugins"]] == ["KhaiLoud"]
