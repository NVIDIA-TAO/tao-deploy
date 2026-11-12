# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deployment steps of the model gear: check the deployment on the target, profile the students, score
them where they deploy, compile the pick. ``measure_students`` has no component yet (``not_implemented``);
the rest run as Jobs on the deploy worker. Option defaults come from the step catalog."""
from khai.core.cv.vocab import ComponentId, Slot, StopCause

from khai.harness.cv.documents import SCHEMA_VERSION
from khai.harness.cv.runner.engine import output_of, stop_when
from khai.harness.cv.runner.gears.common.base import not_built


def check_deployment(plan, step_id, options):
    """Measure a checkpoint where it runs: the bound model (pack and configuration, so the worker can
    load it), timed on samples of ``options["role"]``; its result says whether the KPI's guards hold
    on the measurements.
    """
    binding = plan.binding
    plan.add(
        step_id,
        (
            ComponentId.DEPLOYMENT_CHECKER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": binding.model,
                "pack": binding.pack,
                "config": binding.config,
                "checkpoint": plan.slots[options["of"]],
                "dataset": plan.dataset(options["role"]),
                "dataset_role": options["role"],
                "deployment": options["deployment"],
                "guards": (plan.kpi or {}).get("guards", []),
            },
        ),
        [stop_when(["holds"], True, StopCause.DEPLOYMENT_MET)],
    )


measure_students = not_built(
    "measure_students",
    "profiling candidates on the target before training needs a measure component for students",
)


def student_eval(plan, step_id, options):
    """Score the students or student of the ``of`` slot on ``role`` against the KPI, measured where they
    deploy; the scores slot reads them, and a search round's scores join ``search_history``.
    """
    of = options["of"]
    plan.add(
        step_id,
        (
            ComponentId.STUDENT_EVALUATOR,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                of: plan.slots[of],
                "dataset": plan.dataset(options["role"]),
                "dataset_role": options["role"],
                "deployment": options["deployment"],
                "kpi": plan.kpi,
                **({"scoring": plan.scoring} if plan.scoring is not None else {}),
            },
        ),
    )
    plan.give(Slot.SCORES, step_id, "scores")
    if of == Slot.STUDENTS:
        plan.search_history.append(output_of(step_id, "scores"))


def compile_student(plan, step_id, options):
    """Compile the chosen student for its deployment target; the engine slot reads the result."""
    plan.add(
        step_id,
        (
            ComponentId.COMPILER,
            {
                "schema_version": SCHEMA_VERSION,
                "model": plan.binding.model,
                "student": plan.slots[Slot.STUDENT],
                "deployment": options["deployment"],
            },
        ),
    )
    plan.give(Slot.ENGINE, step_id, "engine")
