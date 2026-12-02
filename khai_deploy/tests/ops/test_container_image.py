# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy container image (needs the Docker daemon and the built image): ``describe`` reports the
deploy stack and its two operations, the entrypoint's user is not root and the five mount points exist.
Skipped without Docker or the image."""
import json
import os
import shutil
import subprocess

import pytest

IMAGE = os.environ.get("KHAI_DEPLOY_IMAGE", "khai-deploy:dev")


def _has_docker():
    if shutil.which("docker") is None:
        return False
    return subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True).returncode == 0


pytestmark = [pytest.mark.integration, pytest.mark.docker,
              pytest.mark.skipif(not _has_docker(), reason="no Docker daemon or the image is not built")]


def test_the_deploy_image_includes_the_cuda_driver_binding():
    # This checks the wheel even on builders without a GPU driver mounted in the container.
    subprocess.run(
        ["docker", "run", "--rm", "--entrypoint", "python3", IMAGE, "-c",
         "from importlib.metadata import version; print(version('pycuda'))"],
        check=True, capture_output=True, text=True,
    )


def test_the_image_describes_the_deploy_stack_as_a_nonroot_user_with_its_mounts():
    run = subprocess.run(["docker", "run", "--rm", IMAGE, "describe"], check=True, capture_output=True, text=True)
    document = json.loads(run.stdout)
    assert set(document["operations"]) == {"compile", "measure"}
    assert set(document["capabilities"]["stacks"]) == {"deploy"}
    whoami = subprocess.run(["docker", "run", "--rm", "--entrypoint", "whoami", IMAGE],
                            check=True, capture_output=True, text=True)
    assert whoami.stdout.strip() != "root"
    mounts = subprocess.run(["docker", "run", "--rm", "--entrypoint", "ls", IMAGE, "/khai"],
                            check=True, capture_output=True, text=True)
    assert {"jobs", "data", "models", "cache", "sealed"} <= set(mounts.stdout.split())
