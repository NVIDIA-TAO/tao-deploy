# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy gear package: its exports, its entry point, the steps' homes in the catalog, the
two-folder import rule, and one step laid out per built builder."""
import ast
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock
import unittest

import yaml

from khai.core.cv.vocab import Answerer, ComponentId, Gear, Slot, StopCause
from khai.core.cv.defaults import load
from khai.core.errors import KhaiError
from pathlib import Path

import khai.core.cv
from khai.harness.cv.runner import gears
from khai.harness.cv.runner.gears import StepPlan

from khai_deploy import gear


class PackageTests(unittest.TestCase):
    def test_the_package_exports_the_gear_names(self):
        self.assertIs(gear.GEAR, Gear.MODEL_GEAR)
        self.assertEqual(set(gear.STEPS), {"check_deployment", "compile", "measure_students", "student_eval"})
        self.assertEqual((gear.PREPARE, gear.DEFAULTS), ({}, {}))
        self.assertTrue(callable(gear.register))

    def test_every_step_type_is_in_the_model_gear_catalog(self):
        steps_dir = Path(khai.core.cv.__file__).parent / "workflows" / "steps"
        catalog = yaml.safe_load((steps_dir / "model_gear.yaml").read_text())
        for key in gear.STEPS:
            self.assertIn(key, catalog, key)

    def test_the_package_registers_with_the_runner(self):
        self.assertIn("khai_deploy.gear", [package.__name__ for package in gears.packages()])
        self.assertIs(gears.steps()["compile"], gear.compile_student)

    def test_gear_imports_only_the_allowed_harness_modules(self):
        """The gear imports the harness only through the allowed runner/document modules, and
        never the op runtime (``khai.op`` — lint-imports cannot name a subpackage of the external
        ``khai`` distribution, so this AST check covers that boundary)."""
        allowed = {"khai.harness.cv.documents", "khai.harness.cv.errors", "khai.harness.cv.runner.engine",
                   "khai.harness.cv.runner.engine.components", "khai.harness.cv.registries.packaged",
                   "khai.harness.cv.runner.gears.common"}
        offenders = []
        for path in sorted(Path(gear.__file__).parent.rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                names = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    names = [node.module]
                elif isinstance(node, ast.Import):
                    names = [a.name for a in node.names]
                for name in names:
                    if name == "khai.op" or name.startswith("khai.op."):
                        offenders.append(f"{path.name}: {name}")
                    elif name.startswith("khai.harness") and not any(
                            name == mod or name.startswith(mod + ".") for mod in allowed):
                        offenders.append(f"{path.name}: {name}")
        self.assertEqual(offenders, [])


def _plan(**kw):
    """A StepPlan like the harness tests build one, with the slots the deploy steps read."""
    binding = SimpleNamespace(model="siglip2-pas", pack="packs/siglip2", config={}, profile="embedding.retrieval.v1")
    plan = StepPlan(
        None, binding,
        checkpoint={"$from": "teacher"},
        datasets={role: {"role": role} for role in ("benchmark", "proxy")},
        kpi=kw.get("kpi"), scoring=kw.get("scoring"), snapshots={},
        answerer=Answerer.POLICY, defaults=load({"methods": {}}), settings={},
    )
    plan.slots["checkpoint"] = {"from": "teacher"}
    plan.slots[Slot.STUDENT] = {"$from": "students"}
    return plan


class StepTests(unittest.TestCase):
    def test_measure_students_fails_not_implemented_naming_the_step(self):
        with self.assertRaises(KhaiError) as raised:
            gear.measure_students(_plan(), "m", {})
        self.assertEqual(raised.exception.code, "not_implemented")
        self.assertIn("measure_students", str(raised.exception))

    def test_check_deployment_lays_out_the_deployment_checker_with_its_stop(self):
        plan = _plan(kpi={"guards": ["latency < 10"]})
        gear.check_deployment(plan, "check", {"of": "checkpoint", "role": "benchmark", "deployment": {"device": "trt"}})
        step = plan.steps[-1]
        self.assertEqual(step["component"], ComponentId.DEPLOYMENT_CHECKER)
        request = step["input"]
        self.assertEqual((request["model"], request["checkpoint"]), ("siglip2-pas", {"from": "teacher"}))
        self.assertEqual(request["guards"], ["latency < 10"])
        stop, = step["stop_if"]
        self.assertEqual((stop["path"], stop["value"], stop["reason"]), (["holds"], True, StopCause.DEPLOYMENT_MET))

    def test_student_eval_gives_the_scores_slot(self):
        plan = _plan()
        gear.student_eval(plan, "score", {"of": Slot.STUDENT, "role": "benchmark", "deployment": {}})
        self.assertEqual(plan.slots[Slot.SCORES]["$from"], "score")
        self.assertEqual(plan.slots[Slot.SCORES]["path"], ["scores"])

    def test_compile_student_gives_the_engine_slot(self):
        plan = _plan()
        gear.compile_student(plan, "build", {"deployment": {"device": "trt"}})
        step = plan.steps[-1]
        self.assertEqual(step["component"], ComponentId.COMPILER)
        self.assertEqual(step["input"]["deployment"], {"device": "trt"})
        self.assertEqual((plan.slots[Slot.ENGINE]["$from"], plan.slots[Slot.ENGINE]["path"]), ("build", ["engine"]))


def test_importing_the_gear_package_first_never_cycles():
    """``import khai_deploy.gear`` before the runner must not re-enter this package's own entry-point
    load (the gears tables build on first use, not at import)."""
    code = ("import khai_deploy.gear\n"
            "from khai.harness.cv.runner import gears\n"
            "assert any(p.__name__ == 'khai_deploy.gear' for p in gears.packages())\n")
    subprocess.run([sys.executable, "-c", code], check=True)
