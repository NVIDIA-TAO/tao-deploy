# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The KPI & Config checker's branch (``khai.core.cv.vocab.Branch``) says what is unmet
(``task_unmet``, ``system_unmet``) or ``stop``; it used to name the gear to run next
(``data_gear``, ``model_gear``). Nothing this image declares uses a branch value, old or new: a
gear is named only as the gear a step type is part of. The value set is read from tao-khai, so
these tests pass with either."""

import re
from pathlib import Path

import yaml
from khai.core.cv.vocab import Branch

PACKAGE = Path(__file__).resolve().parents[2]
GEAR = PACKAGE / "gear"
RETIRED = {"data_gear", "model_gear"}  # the branch values that named a gear
STOP = "stop"  # a word of the summaries too: never a branch here
BRANCHES = (RETIRED | set(Branch.values())) - {STOP}
OWN_NAME = re.compile(r"^steps\.yaml/[a-z_]+/gear$")  # where a gear's name is the gear's own


def _texts(value, where):
    """``(path, text)`` of every string in ``value``: keys and leaves."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield f"{where}/{key}", str(key)
            yield from _texts(item, f"{where}/{key}")
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item, where)
    elif isinstance(value, str):
        yield where, value


def _branch_words(text: str) -> set:
    return set(re.findall(r"[a-z0-9_]+", text.lower())) & BRANCHES


def test_the_value_set_is_tao_khais():
    values = set(Branch.values())
    assert STOP in values and len(values) == 3
    assert values - {STOP} in ({"task_unmet", "system_unmet"}, RETIRED)


def test_no_declaration_uses_a_branch_value():
    """The step types name ``model_gear`` as their gear, and nothing else names a branch."""
    files = [GEAR / "steps.yaml", GEAR / "components.yaml", *sorted((PACKAGE / ".agents" / "skills").rglob("*.yaml"))]
    found = [path for file in files
             for path, text in _texts(yaml.safe_load(file.read_text()), file.name) if _branch_words(text)]
    steps = yaml.safe_load((GEAR / "steps.yaml").read_text())
    steps = {name: step for name, step in steps.items() if name != "slots"}
    assert sorted(found) == sorted(f"steps.yaml/{name}/gear" for name in steps)
    assert all(OWN_NAME.match(path) for path in found)
    assert {step["gear"] for step in steps.values()} == {"model_gear"}
