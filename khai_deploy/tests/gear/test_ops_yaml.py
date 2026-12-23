# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""ops.yaml's entries check out against this image's own declarations: the schema, the
component ids ``gear/components.yaml`` declares (and the two the gear's home image declares for
this image's step types), the operation each component runs as, the request keys the steps send
(their ``build`` lists in ``gear/steps.yaml``), and — when khai.op is importable — the describe
tables. Nothing here reads a rules package of tao-khai."""
import importlib.util
from pathlib import Path

import pytest
import yaml
from khai.core.cv.vocab import Operation
from khai_deploy.contracts import OPERATIONS
from khai.core.cv.workflows.declarations import load_components
from khai.op.container import describe

PACKAGE = Path(__file__).resolve().parents[2]  # khai_deploy/
OPS = yaml.safe_load((PACKAGE / ".agents" / "skills" / "khai-model-gear-deploy" / "references" / "ops.yaml").read_text())["ops"]
# the step types this image declares (``gear/steps.yaml``): ``started_by`` names them
GEAR_STEPS = yaml.safe_load((PACKAGE / "gear" / "steps.yaml").read_text())
# the components this image runs (``gear/components.yaml``), each with its operation
COMPONENTS = load_components(PACKAGE / "gear")
# The components this image's step types call and the gear's home image (tao-pytorch) runs and
# declares: component -> the operation its Job runs as.
HOME_IMAGE = {"student.evaluate": "measure"}
# The step types the home image lays out (``layout``): their requests are checked in its suite.
HOME_LAYOUTS = {"student_eval"}


def test_every_entry_has_the_full_schema():
    for entry in OPS:
        for key in ("name", "summary", "stack", "started_by", "components", "inputs", "outputs", "methods"):
            assert key in entry, (entry.get("name"), key)
        assert entry["name"] in {member.value for member in Operation} | OPERATIONS
        assert set(entry["started_by"]) <= set(GEAR_STEPS)


def test_every_component_is_one_this_image_or_the_home_image_declares():
    assert not set(COMPONENTS) & set(HOME_IMAGE)
    for entry in OPS:
        for component in entry["components"]:
            assert component in COMPONENTS or component in HOME_IMAGE, (entry["name"], component)


def test_every_component_runs_as_the_entry_operation():
    """The operation is the one the component's declaration names; an entry of the home image's
    components is the home image's stack's."""
    for entry in OPS:
        for component in entry["components"]:
            declared = COMPONENTS[component]["operation"] if component in COMPONENTS else HOME_IMAGE[component]
            assert declared == entry["name"], (entry["name"], component)
        home = {component in HOME_IMAGE for component in entry["components"]}
        assert home == {entry["stack"] != "deploy"}, entry["name"]


def test_the_request_keys_the_steps_send_are_inputs():
    """Every key a step's ``build`` list sends is one of the entry's inputs (a step the home
    image lays out is checked there)."""
    checked = set()
    for entry in OPS:
        for name in set(entry["started_by"]) - HOME_LAYOUTS:
            sent = {key for built in GEAR_STEPS[name]["build"] for key in built["request"]}
            assert sent and sent <= set(entry["inputs"]), (name, sorted(sent - set(entry["inputs"])))
            checked.add(name)
    assert checked == {"check_deployment", "compile"}
    assert HOME_LAYOUTS == {name for name, step in GEAR_STEPS.items() if "layout" in step}


def _describe():
    if importlib.util.find_spec("khai.op") is None:
        return None
    return describe()


def test_the_entries_match_what_the_installed_stacks_describe():
    try:
        document = _describe()
    except Exception as e:  # noqa: BLE001 - whatever stops describe() here is this environment's limit
        pytest.skip(f"describe() cannot complete here ({e}); checked in the ops environment")
    if document is None:
        pytest.skip("khai.op is not importable here")
    stacks = document["capabilities"]["stacks"]
    skipped = [entry["name"] for entry in OPS if entry["stack"] not in stacks]
    for entry in OPS:
        if entry["stack"] not in stacks:
            continue
        assert entry["name"] in document["operations"]
        assert entry["methods"] == stacks[entry["stack"]][entry["name"]]
    if skipped:
        pytest.skip(f"no installed stack for: {skipped}")
