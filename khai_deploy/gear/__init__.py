# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy part of the model gear's rules: the deployment steps the host's workflow runner calls
(``khai.gears`` "model_gear_deploy")."""
from khai.core.cv.vocab import Gear

from khai_deploy.gear.steps import check_deployment, compile_student, measure_students, student_eval

GEAR = Gear.MODEL_GEAR
STEPS = {
    "check_deployment": check_deployment,
    "measure_students": measure_students,
    "student_eval": student_eval,
    "compile": compile_student,
}
PREPARE = {}
DEFAULTS = {}


def register(registry):
    """The deploy rules add no method decisions or selections: their steps run as Jobs on the deploy
    worker, not as runner-side decisions. They register nothing."""
