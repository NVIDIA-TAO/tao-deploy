# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The two-folder import rule in string form too: ops names no host/gear package in a string literal;
gear names no ops/other-package name in a string literal."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "ops"
RULES = ROOT / "gear"


def _strings(folder):
    for path in sorted(folder.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                yield path, node.value


def test_ops_names_no_forbidden_package_in_a_string():
    offenders = [f"{p}: {s[:50]!r}" for p, s in _strings(OPS)
                 for name in ("khai.harness", "khai_data_services", "khai_pytorch", "khai_deploy.gear") if name in s]
    assert offenders == []


def test_gear_names_no_forbidden_package_in_a_string():
    offenders = [f"{p}: {s[:50]!r}" for p, s in _strings(RULES)
                 for name in ("khai.op", "khai_deploy.ops", "khai_data_services", "khai_pytorch", "khai_automl") if name in s]
    assert offenders == []
