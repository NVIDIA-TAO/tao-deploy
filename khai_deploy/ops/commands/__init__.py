# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy ops as commands: ``khai-op <operation> --...``, for a workflow step or a shell that has no Job.

A command does what the operation's Job does, with the same method: it stages the files it is given, runs the method and
writes the result document and the files it names into ``--output``. One file each: ``build_plugin``, ``compile``,
``run_engine``, ``measure``, ``profile_engine`` and ``profile_kernels``; what they share is ``khai.op.commands``.

The result document names the files written beside it as ``{"path": ..., "schema": ...}``, the path below its folder. A
command reads such a document of another command, and one whose references are ``file://`` URIs (a Job's, or a workflow
engine's). The log goes to stderr, the result document also to stdout. A failure prints its reason last and exits as the
Job does (``khai.core.cv.container.Exit``): 2 when the input is at fault, 3 for what is not built, else 20.
"""
from khai.core.cv.vocab import Operation
from khai_deploy.ops.commands.build_plugin import build_plugin
from khai_deploy.ops.commands.compile import compile_engines
from khai_deploy.ops.commands.measure import measure
from khai_deploy.ops.commands.profile_engine import profile_engine
from khai_deploy.ops.commands.profile_kernels import profile_kernels
from khai_deploy.ops.commands.run_engine import run_engine

COMMANDS = {Operation.BUILD_PLUGIN.value: build_plugin, Operation.COMPILE.value: compile_engines,
            Operation.RUN_ENGINE.value: run_engine, Operation.MEASURE.value: measure,
            Operation.PROFILE_ENGINE.value: profile_engine, Operation.PROFILE_KERNELS.value: profile_kernels}

__all__ = ["COMMANDS"]
