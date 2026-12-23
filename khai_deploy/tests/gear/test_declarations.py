# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy image's declarations (``gear/steps.yaml`` and ``gear/components.yaml`` — the model
gear's second image: no ``gear.yaml``, no workflows, no decisions) validate with tao-khai's
declaration checks for the keys tao-khai knows; each step type is attributed to ``model_gear``
and its ``build`` lists lay out the expected Jobs.

``REFUSED`` records the keys the declarations write that tao-khai's checker does not know yet;
they are taken out before its checks run. The record is exact: when tao-khai learns a key, the
test that compares it fails, and the key leaves the record."""

import json
import re
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from khai.core.cv.schema.metrics import MetricDefinition
from khai.core.cv.vocab import COMPONENT_VERSION, Answerer, Role, StopCause
from khai.core.cv.workflows.declarations import (
    Declarations,
    GearEntry,
    declarations,
    installed,
    load_components,
)
from khai.core.cv.workflows.engine import ENGINE_ENTRY
from khai.core.cv.workflows.steps import StepType, options
from khai.core.cv.workflows.steps import steps as step_catalog
from khai.harness.cv.runner import steps as engine_steps
from khai.harness.cv.runner.steps import StepPlan

PACKAGE = Path(__file__).resolve().parents[2]
GEAR = PACKAGE / "gear"
# The keys the declarations write that tao-khai's checker does not know yet: none — the
# integrated checker takes every key they declare (the test below fails when it learns a new
# one, so this record only ever shrinks).
REFUSED = {
    "steps.yaml, a step type": [],
    "the gear's entry": [],
}
# The step types a decision of the gear's home image (tao-pytorch) lays out: step type -> the
# decision component ``layout`` names. This image registers no decision.
LAYOUTS = {"student_eval": "model.student_eval.layout"}
# The stop causes this image's step types name that are not the engine's: the gear's own text.
# The gear's ``gear.yaml`` (in its home repo, the model image's) gives each its contract reason.
GEAR_CAUSES = ("deployment_met",)


def _yaml(path: Path):
    return yaml.safe_load(path.read_text()) or {}


def _without(document, keys):
    return {key: value for key, value in document.items() if key not in keys}


def _entry() -> dict:
    """The image's whole entry, as its files declare it: no ``gear.yaml`` (``gear`` is null),
    its ``steps.yaml``, ``components.yaml`` and ``metrics.yaml``, no workflow."""
    steps = _yaml(GEAR / "steps.yaml")
    return {"gear": None, "steps": _without(steps, ("slots",)), "slots": steps.get("slots", {}),
            "workflows": {}, "components": load_components(GEAR),
            "metrics": list(_yaml(GEAR / "metrics.yaml") or [])}


def _known_entry() -> dict:
    """The entry with the keys tao-khai's checker refuses taken out."""
    whole = _without(_entry(), REFUSED["the gear's entry"])
    whole["steps"] = {name: _without(step, REFUSED["steps.yaml, a step type"])
                      for name, step in whole["steps"].items()}
    return whole


def _declarations() -> Declarations:
    """What ``describe()`` emits for this image, for the keys tao-khai knows: the ``deploy``
    document; every step type is filed ``gear: model_gear``."""
    return Declarations.model_validate({"gears": {"deploy": _known_entry()}})

def _gear_step_types():
    """The step types this repo declares: the installed ones without the engine's own
    (``run_code``, ``evaluate_predictions`` — ``khai.core.cv.workflows.engine``), which every image
    runs and no gear declares."""
    return {name: entry for name, entry in _declarations().step_types().items()
            if name not in ENGINE_ENTRY["steps"]}



def test_the_documents_validate():
    assert _declarations().gears
    assert not (GEAR / "gear.yaml").exists() and not (GEAR / "workflows").exists()
    assert not (GEAR / "decisions").exists()


def test_the_checker_refuses_exactly_the_recorded_keys():
    whole = _entry()
    step_keys = {key for step in whole["steps"].values() for key in step}
    refused = {
        "steps.yaml, a step type": sorted(step_keys - set(StepType.model_fields)),
        "the gear's entry": sorted(set(whole) - set(GearEntry.model_fields)),
    }
    assert refused == REFUSED
    # the entry as written passes the checker: nothing it declares is refused
    Declarations.model_validate({"gears": {"deploy": whole}})


def test_a_step_type_has_a_build_list_or_a_layout_of_the_home_image():
    """``student_eval`` is laid out by a decision of the gear's home image; no step type has
    both, and ``measure_students`` has neither (not built)."""
    steps = _entry()["steps"]
    assert {name: step["layout"] for name, step in steps.items() if "layout" in step} == LAYOUTS
    assert not [name for name, step in steps.items() if "layout" in step and "build" in step]
    assert {name for name, step in steps.items() if "layout" not in step and "build" not in step} == {
        "measure_students"}


def test_each_step_type_validates_and_is_the_model_gears():
    """tao-khai declares no catalog of its own: each step type validates as a ``StepType`` and is
    attributed to ``model_gear`` (this image is the model gear's second image)."""
    for name, (gear, spec) in _gear_step_types().items():
        StepType.model_validate_json(json.dumps({**spec, "gear": gear}))
        assert gear == "model_gear", name


# ---- build lists (spec 5.4) ----------------------------------------------------------------------
# The step types whose Jobs ``steps.yaml`` lays out. Every other step type of this gear has no
# ``build`` list on purpose: ``measure_students`` is not built (tao-khai fails
# ``not_implemented``); ``student_eval`` appends its scores to the search history only when it
# scores the round's students (``of: students``), a condition the build grammar cannot say, so
# the gear's home image lays it out (``LAYOUTS``).
BUILT = {"check_deployment", "compile", "engine_eval"}


def _build_lists():
    """``{step type: its build list}`` for the step types that declare one."""
    return {
        name: spec["build"]
        for name, (_, spec) in _gear_step_types().items()
        if spec.get("build") is not None
    }


def test_the_build_lists_are_the_expected_ones():
    assert set(_build_lists()) == BUILT


def test_each_build_list_stays_inside_the_build_grammar():
    """tao-khai refuses a list that uses a form or field outside its build grammar when the step
    catalog loads (``declarations.check_build``; the grammar's table is the docstring of
    ``khai.harness.cv.runner.steps.build``). Beyond that, a list gives only the slots its step type
    declares and stops with known causes."""
    with installed(_declarations()):
        catalog = step_catalog()
    for name, entries in _build_lists().items():
        assert entries and catalog[name].build is not None, name
        for entry in entries:
            for slot in entry.get("give", {}):
                assert slot in catalog[name].gives, f"{name} gives {slot}, not declared in gives"
            for stop in entry.get("stop_if", []):
                if "cause" in stop:
                    assert stop["cause"] in {*StopCause.values(), *GEAR_CAUSES}, name


def test_a_build_list_outside_the_grammar_is_refused():
    """The check above is tao-khai's: one unknown form in one of this gear's lists and the step
    catalog does not load."""
    document = _declarations().model_dump()
    (gear,) = document["gears"].values()
    name = min(BUILT)
    entry = {**gear["steps"][name]["build"][0], "request": {"field": {"$no_such_form": "x"}}}
    gear["steps"][name] = {**gear["steps"][name], "build": [entry]}
    refused = pytest.raises(ValueError, match=rf"{name} build entry 0: unknown form \{{\$no_such_form")
    with refused, installed(document):
        step_catalog()


def _plan(state):
    """A plan in a round with every dataset role and a toy binding, in ``state``: its ``slots``
    and any of ``kpi``, ``scoring``, ``answerer``, ``patience``, ``round``, ``rounds``, ``trained``
    and ``kept``."""
    binding = SimpleNamespace(
        model="toy-model",
        pack="packs/toy",
        config={"lr": 0.01},
        options={},
        fingerprint="b" * 64,
        spec=SimpleNamespace(analyzer="analyze.toy-model.referring", failure_kinds=("miss",),
                             task_profile="embedding.retrieval.v1"),
    )
    plan = StepPlan(
        None,
        binding,
        checkpoint={"uri": "file:///start.pth"},
        datasets={role: {"uri": f"file:///{role}"} for role in Role.values()},
        kpi=deepcopy(state.get("kpi")),
        scoring=deepcopy(state.get("scoring")),
        snapshots={},
        answerer=state.get("answerer", Answerer.POLICY),
        patience=state.get("patience", 1),
        state_names=declarations().state_names(),
    )
    plan.part = "round"
    plan.round, plan.rounds = state.get("round", 0), state.get("rounds", 0)
    plan.slots.update(deepcopy(state.get("slots", {})))
    plan.trained = deepcopy(list(state.get("trained", ())))
    plan.kept = deepcopy(list(state.get("kept", ())))
    for name in plan.state_names:
        if state.get(name) is not None:
            plan.state[name] = deepcopy(state[name])
    return plan


def _laid_out(builder, entry, state):
    """What ``builder`` records for step ``entry`` on a fresh plan in ``state``, as JSON data."""
    plan = _plan(state)
    builder(plan, entry.get("id", entry["step"]), options(entry))
    recorded = {"steps": plan.steps, "slots": plan.slots, "sources": plan.sources,
                "kept": plan.kept, "search_history": plan.state.get("search_history") or [],
                "trained": plan.trained}
    return json.loads(json.dumps(recorded))


def _job(step_id, component, request, **more):
    """A step of the graph as ``StepPlan.add`` records it in a round."""
    return {"id": step_id, "component": component, "version": COMPONENT_VERSION, "input": request,
            **more, "part": "round"}


STUDENT = {"$from": "pareto", "path": ["student"]}
EXPORTED = {"$from": "export_student", "path": []}
COMPILED = {"$from": "compile_student", "path": []}
START = {"uri": "file:///start.pth"}
DEPLOYMENT = {"device": "orin", "runtime": "trt"}
OBJECTIVES = [{"task": "retrieval", "metric": "map", "direction": "maximize", "target": 0.9}]
GUARDS = [{"metric": "latency_ms", "max": 20}]
HOLDS = [{"path": ["holds"], "op": "eq", "value": True, "reason": "deployment_met"}]
# (step entry, plan state, the Jobs the step adds, the slots and run state after it)
CASES = [
    (  # the KPI has guards: the first of the two alternative entries
        {"step": "check_deployment", "id": "gate", "deployment": DEPLOYMENT},
        {"slots": {"engine": COMPILED}, "kpi": {"objectives": OBJECTIVES, "guards": GUARDS}},
        [
            _job(
                "gate",
                "student.check-deployment",
                {"schema_version": 1, "model": "toy-model", "compiled": COMPILED,
                 "deployment": DEPLOYMENT, "guards": GUARDS},
                stop_if=HOLDS,
            )
        ],
        {},
    ),
    (  # the KPI has no guards: the second entry, with an empty list
        {"step": "check_deployment", "deployment": DEPLOYMENT},
        {"slots": {"engine": COMPILED}, "kpi": {"objectives": OBJECTIVES}},
        [
            _job(
                "check_deployment",
                "student.check-deployment",
                {"schema_version": 1, "model": "toy-model", "compiled": COMPILED,
                 "deployment": DEPLOYMENT, "guards": []},
                stop_if=HOLDS,
            )
        ],
        {},
    ),
    (  # the export's whole result in, the compiler's whole result out (``khai_deploy.contracts.Compiled``)
        {"step": "compile", "deployment": DEPLOYMENT},
        {"slots": {"student": STUDENT, "exported": EXPORTED}},
        [
            _job(
                "compile",
                "student.compile",
                {"schema_version": 1, "model": "toy-model", "exported": EXPORTED,
                 "deployment": DEPLOYMENT},
            )
        ],
        {"slots": {"engine": {"$from": "compile", "path": []}}},
    ),
    (  # infer on the deploy worker, score on the engine's own component (``of: task``)
        {"step": "engine_eval", "role": "proxy", "deployment": DEPLOYMENT},
        {"slots": {"engine": COMPILED, "exported": EXPORTED},
         "kpi": {"objectives": OBJECTIVES},
         "scoring": {"tolerance": "exact"}},
        [
            _job(
                "engine_eval_infer",
                "student.engine-eval",
                {"schema_version": 1, "model": "toy-model",
                 "task": "embedding.retrieval.v1", "compiled": COMPILED, "exported": EXPORTED,
                 "unlabeled_dataset": {"uri": "file:///proxy"}, "dataset_role": "proxy",
                 "kpi": {"objectives": OBJECTIVES}, "method": {"name": "trt_accuracy"}},
            ),
            _job(
                "engine_eval",
                "khai.score.predictions",
                {"schema_version": 1, "task": "embedding.retrieval.v1",
                 "dataset": {"uri": "file:///proxy"}, "dataset_role": "proxy",
                 "predictions": {"$from": "engine_eval_infer", "path": ["predictions"]},
                 "task_options": {"tolerance": "exact"},
                 "binding_digest": "b" * 64,
                 "checkpoint": {"$from": "compile_student", "path": ["checkpoint"]}},
            ),
        ],
        {"slots": {"predictions": {"$from": "engine_eval_infer", "path": ["predictions"]},
                   "evaluation": {"$from": "engine_eval", "path": []}}},
    ),
]


def test_each_build_list_lays_out_its_jobs():
    """The generic builder turns each ``build`` list into the expected Jobs, slots and run state.
    (tao-khai's Python builders, which this test also ran while tao-khai carried them, never
    covered a step type of ``BUILT``: there is no recorded builder to compare with.)"""
    assert {entry["step"] for entry, _, _, _ in CASES} == BUILT
    with installed(_declarations()):
        for entry, state, steps, after in CASES:
            name = entry["step"]
            built = engine_steps.builder(name)
            assert built.__module__ == "khai.harness.cv.runner.steps.build", name
            recorded = _laid_out(built, entry, state)
            assert recorded["steps"] == steps, name
            slots = after.get("slots", {})
            assert {slot: recorded["slots"][slot] for slot in slots} == slots, name
            assert recorded["kept"] == after.get("kept", state.get("kept", [])), name
            assert recorded["search_history"] == [], name


def test_compile_reads_the_slot_it_needs():
    """``compile`` needs ``exported`` and reads that slot, nothing else: a workflow whose export
    step gave it compiles without a ``student`` slot."""
    entry, state = {"step": "compile", "deployment": DEPLOYMENT}, {"slots": {"exported": EXPORTED}}
    with installed(_declarations()):
        assert step_catalog()["compile"].needs == ["exported"]
        recorded = _laid_out(engine_steps.builder("compile"), entry, state)
    assert recorded["steps"][0]["input"]["exported"] == EXPORTED
    assert "student" not in recorded["steps"][0]["input"]


def test_the_metrics_file_declares_what_trt_latency_reports():
    """``gear/metrics.yaml`` declares (``khai.cv.metric-definition.v1``) the system metrics the
    image's ``measure.trt_latency`` Job writes into a ``DeploymentCheck``'s ``measured`` — the
    definitions ``task: system`` KPI entries judge against, joined under
    ``capabilities.metrics``."""
    source = (PACKAGE / "ops" / "methods" / "measure" / "trt_latency.py").read_text()
    reported = set(re.findall(r'"(latency_ms|latency_p95_ms|throughput_per_s|memory_mb|engine_mb)"', source))
    declared = [MetricDefinition.parse(entry, "gear metrics.yaml") for entry in _yaml(GEAR / "metrics.yaml")]

    assert {metric.id for metric in declared} == reported == {
        "latency_ms", "latency_p95_ms", "throughput_per_s", "memory_mb", "engine_mb"
    }
    for metric in declared:
        assert metric.concern == "system"
        assert metric.direction == ("maximize" if metric.id == "throughput_per_s" else "minimize")
        assert metric.bounds[0] == 0
    # the entry's ``metrics`` list validates into the joined declarations with them
    entry = _declarations().gears["deploy"]
    assert {metric.id for metric in entry.metrics} == reported
