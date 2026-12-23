# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``gear/components.yaml``: the file is what its generator writes from the stack's request and
result classes, it declares the components this image's plug-in runs and no other image's, and
the request each ``build`` entry writes has the shape its component's request schema asks for
(this image's declaration, or tao-khai's classes for the component the gear's home image runs:
the open request and the ``measure`` result both images share)."""

import importlib.util
from copy import deepcopy
from pathlib import Path

import pytest
import yaml
from khai.core.cv.workflows.declarations import Declarations, load_components
from khai.core.validation import validate_json, validate_schema
from khai.op.plugins import active as active_plugins
from khai_deploy.ops.plugin import PACK_BACKED, PLUGIN

PACKAGE = Path(__file__).resolve().parents[2]
GEAR = PACKAGE / "gear"
GENERATOR = PACKAGE / "scripts" / "make_components.py"
COMPONENTS = load_components(GEAR)
STEPS = {name: step for name, step in
         yaml.safe_load((GEAR / "steps.yaml").read_text()).items() if name != "slots"}
REFERENCE = "<a reference>"
# The components this image's step types call and the gear's home image (tao-pytorch) runs and
# declares: they take a checkpoint, which this image cannot load. ``check_deployment``'s build
# list calls the first; ``student_eval``'s layout, answered by the home image, the second.
HOME_IMAGE = ("student.evaluate",)
# The one a build list of this image calls, with its (request, result) classes: tao-khai's,
# since both images read them (the open request, the result of a ``measure`` Job).


def _generator():
    spec = importlib.util.spec_from_file_location("make_components", GENERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _is_reference(value) -> bool:
    """Whether a request value is a build-grammar reference (``{$form: operand}``)."""
    return isinstance(value, dict) and any(str(key).startswith("$") for key in value)


def _option_names(key: str, step: dict) -> list[str]:
    """The field names a request key stands for: itself, or each choice of the option a
    ``{option}`` placeholder names."""
    if not (key.startswith("{") and key.endswith("}")):
        return [key]
    return list(step["options"][key[1:-1]]["choices"])


def request_shapes(entry: dict, step: dict):
    """Every literal request ``entry`` writes, with ``REFERENCE`` where a reference resolves,
    and the fields that hold one (their values are known only when the graph is built)."""
    shapes = [({}, set())]
    for key, value in entry["request"].items():
        grown = []
        for name in _option_names(key, step):
            for shape, references in shapes:
                held = REFERENCE if _is_reference(value) else deepcopy(value)
                marked = references | {name} if _is_reference(value) else references
                grown.append(({**shape, name: held}, marked))
        shapes = grown
    return shapes


def fits(shape: dict, references: set, schema: dict) -> None:
    """``shape`` fits ``schema``: every field is one the schema allows, every required field is
    written and every literal value is valid; a field that holds a reference is checked for its
    name only. ``ValueError`` otherwise."""
    relaxed = deepcopy(schema)
    for name in references & set(relaxed.get("properties", {})):
        relaxed["properties"][name] = {}
    validate_json(shape, relaxed)


def schemas(component: str) -> tuple[dict, dict]:
    """The request and result schemas of a component a build entry calls: this image's
    declaration, else tao-khai's classes of the component the home image declares."""
    return COMPONENTS[component]["request"], COMPONENTS[component]["result"]


def test_the_file_is_what_the_generator_writes():
    assert (GEAR / "components.yaml").read_text() == _generator().rendered()
    assert (GEAR / "schemas.yaml").read_text() == _generator().rendered_schemas()


def test_every_component_names_an_operation_this_image_offers_and_valid_schemas():
    """This image answers no decision: every component is run by a Job of an operation the
    plug-in offers."""
    offered = set(PLUGIN.operations)
    for component, declared in COMPONENTS.items():
        assert set(declared) == {"operation", "uses", "summary", "request", "result"}, component
        assert declared["operation"] in offered, component
        assert set(declared["uses"]) == {"methods", "values"} and declared["summary"], component
        validate_schema(declared["request"])
        validate_schema(declared["result"])


def test_every_component_declared_is_one_this_plug_in_runs():
    """A component is declared by the repository whose image runs it: its operation is one of
    the plug-in's and its name is one the plug-in registers a Job component under (the
    pack-backed table), with the module whose method does the work."""
    offered = {str(operation) for operation in PLUGIN.operations}
    assert set(COMPONENTS) == set(PACK_BACKED) == {
        "student.compile", "student.check-deployment", "student.engine-eval",
    }
    for component, declared in COMPONENTS.items():
        assert declared["operation"] in offered, component
        _, module = PACK_BACKED[component]
        assert declared["uses"]["methods"] == [module], component


def test_no_component_is_declared_by_another_image_too():
    """The home image declares the components it runs for this image's step types, and this
    image declares none of them; with another stack installed beside this one, tao-khai's join
    of their declarations finds no component twice."""
    assert not set(COMPONENTS) & set(HOME_IMAGE)
    entries = {"deploy": {"components": COMPONENTS}}
    for plugin in active_plugins():
        if plugin.gear_root is not None and plugin.gear_root != GEAR:
            entries[plugin.name] = {"components": load_components(plugin.gear_root)}
    joined = Declarations.model_validate({"gears": entries}).components()
    assert set(COMPONENTS) <= set(joined)
    twice = {"gears": {**entries, "copy": {"components": COMPONENTS}}}
    with pytest.raises(ValueError, match="'student.check-deployment' is declared twice"):
        Declarations.model_validate(twice).components()


def test_every_literal_component_of_a_build_entry_is_this_images_or_the_home_images():
    """``compile`` and ``engine_eval``'s infer Job call this image's components;
    ``check_deployment`` calls one the home image runs (``student_eval``'s is named by its
    layout, in the home image); ``engine_eval``'s scoring Job asks for the engine's
    ``evaluate_predictions`` capability (``of: task``), no image named."""
    called = {
        name: {entry["component"] for entry in step.get("build", []) if "component" in entry}
        for name, step in STEPS.items()
    }
    assert called == {"check_deployment": {"student.check-deployment"}, "measure_students": set(),
                      "student_eval": set(), "compile": {"student.compile"},
                      "engine_eval": {"student.engine-eval"}}
    eval_entries = STEPS["engine_eval"]["build"]
    assert eval_entries[1] == {
        "capability": "evaluate_predictions", "of": "task",
        "request": eval_entries[1]["request"], "give": {"evaluation": []},
    }
    assert set().union(*called.values()) <= set(COMPONENTS)
    assert STEPS["student_eval"]["layout"] == "model.student_eval.layout"
    assert set().union(*called.values()) <= set(COMPONENTS) | set(HOME_IMAGE)


def test_each_build_entry_writes_a_request_of_its_components_shape():
    checked = 0
    for step in STEPS.values():
        for entry in step.get("build", []):
            if "component" not in entry:
                continue  # a capability entry names the engine's component, checked in tao-khai
            schema, _ = schemas(entry["component"])
            for shape, references in request_shapes(entry, step):
                fits(shape, references, schema)
                checked += 1
    assert checked >= 3


def test_the_shape_check_refuses_the_request_compile_used_to_write():
    """The defect this check exists for: ``student`` is not a field of the compiler's request,
    and ``exported`` is required."""
    schema = COMPONENTS["student.compile"]["request"]
    entry = {"request": {"schema_version": 1, "model": {"$binding": "model"},
                         "student": {"$slot": "student"}, "deployment": {"$option": "deployment"}}}
    (shape, references), = request_shapes(entry, STEPS["compile"])
    with pytest.raises(ValueError):
        fits(shape, references, schema)


def test_a_give_path_is_a_field_of_the_components_result():
    """A slot reads a path of the result: its first part is a property the result schema has
    (the whole result needs none)."""
    for name, step in STEPS.items():
        for entry in step.get("build", []):
            if "component" not in entry:
                continue  # a capability entry names the engine's component, checked in tao-khai
            properties = schemas(entry["component"])[1].get("properties", {})
            for path in entry.get("give", {}).values():
                assert not path or path[0] in properties, (name, path)
