# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No file under the package or tests/ imports another gear's package than its own."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEARS = ("khai_data_services", "khai_pytorch", "khai_deploy", "khai_automl")
OWN = "khai_deploy"
ALLOWED = {}


def _imports(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


class CrossGearTests(unittest.TestCase):
    def test_no_source_or_test_imports_another_gear_package(self):
        offenders = []
        sources = [path for folder in ("gear", "ops", "tests")
                   for path in (ROOT / folder).rglob("*.py")]
        sources += list(ROOT.glob("*.py"))
        for source in sources:
                for name in _imports(source):
                    for gear in GEARS:
                        if gear == OWN:
                            continue
                        if name == gear or name.startswith(gear + "."):
                            allowed = ALLOWED.get(OWN, {}).get(source.relative_to(ROOT).as_posix(), ())
                            if not any(name == a or name.startswith(a + ".") for a in allowed):
                                offenders.append(f"{source.relative_to(ROOT)}: {name}")
        self.assertEqual(offenders, [])
