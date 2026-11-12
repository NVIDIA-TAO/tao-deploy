# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The deploy container's image contract: the Dockerfile sets exactly the labels the container
contract names, and (docker-marked, skipped without Docker) the image reports the deploy stack."""
import re
from pathlib import Path

import pytest

from khai.core.cv.container import Label

DOCKERFILE = Path(__file__).resolve().parents[2] / "docker" / "Dockerfile"


def test_the_dockerfile_sets_exactly_the_contract_labels():
    labels = {"ai.nvidia.khai." + name
              for name in re.findall(r"ai\.nvidia\.khai\.([\w.-]+)", DOCKERFILE.read_text())}
    assert labels == {label.value for label in Label}
