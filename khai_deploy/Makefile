# khai-deploy: the deploy part of the model gear — gear rules for the host, ops for the deploy container.
# tao-core is this repository's tao-core submodule (khai/tao-khai, pinned): TAO_CORE names it; its khai/
# folder is the `khai` project.
TAO_CORE ?= ../tao-core
KHAI = $(TAO_CORE)/khai
PY ?= python3.12
VERSION_OF = sed -n 's/^version = "\(.*\)"/\1/p'
CONTRACT_OF = sed -n 's/^CONTRACT_VERSION = \([0-9][0-9]*\).*/\1/p'
# `make wheels` builds the wheels in place, from this checkout, so a package that is a symlink is packaged as the
# checkout has it: with uv when it is installed, else with $(PY) and pip (UV= forces pip). KHAI_DEPLOY_IMAGE names
# the image `make image` builds and `make image-check` checks, as in the container tests.
UV := $(shell command -v uv 2>/dev/null)
KHAI_DEPLOY_IMAGE ?= khai-deploy:dev

# The image check: after each stack's register(), every module of the image's stack packages (its khai.stacks entry
# points) and of khai.op imports in the image, as a Job's loads would, so a module the wheels lack fails the build
# instead of a Job.
define IMAGE_CHECK
import importlib, pkgutil, sys
from importlib.metadata import entry_points
from khai.op.plugins import registries
registries()
packages = sorted({entry.value.split(".")[0] for entry in entry_points(group="khai.stacks")} | {"khai.op"})
failed, count = [], 0
for name in packages:
    for module in pkgutil.walk_packages(importlib.import_module(name).__path__, name + ".", onerror=lambda _: None):
        count += 1
        try:
            importlib.import_module(module.name)
        except Exception as error:
            failed.append(f"{module.name}: {type(error).__name__}: {error}")
print(f"image check: {count - len(failed)} of {count} modules of {', '.join(packages)} import")
for line in failed:
    print(f"  {line}", file=sys.stderr)
sys.exit(1 if failed else 0)
endef
export IMAGE_CHECK
CHECK_IMAGE = docker run --rm --network none --entrypoint python3 $(KHAI_DEPLOY_IMAGE) -c "$$IMAGE_CHECK"

# The deploy image's base: its TensorRT, CUDA and Python are what the ops run on (x86_64, DGX Spark and,
# with ARCH=arm64, Jetson Thor: README.md).
BASE_IMAGE ?= nvcr.io/nvidia/tensorrt:26.03-py3
# How Docker gives the container the GPUs: --gpus needs Docker's nvidia runtime
# (nvidia-ctk runtime configure --runtime=docker); with CDI only, GPUS='--device nvidia.com/gpu=all'.
# On a Jetson, --gpus fails unless the nvidia runtime is named: GPUS='--runtime nvidia --gpus all'.
GPUS ?= --gpus all
IMAGE_VENV = .venv-image
# Test-only tools of image-dev, at TAO's pins (docker/requirements-dev.txt): onnx builds the gpu tests' tiny graphs.
# NumPy stays the base image's (pinned to its version), as in the deploy image.
IMAGE_TEST_TOOLS = onnx==1.21.0
# Extra docker run options for image-shell/image-test, e.g. DOCKER_ARGS='-v /data:/data:ro'.
DOCKER_ARGS ?=
IN_IMAGE = docker run --rm $(TTY) $(GPUS) --shm-size 8g --user $$(id -u):$$(id -g) -e HOME=/tmp \
	-v $(abspath .):/khai_deploy -v $(abspath $(KHAI)):/khai -w /khai_deploy $(DOCKER_ARGS) $(BASE_IMAGE)

.PHONY: dev test lint wheels image image-check image-dev image-shell image-test
dev:
	@test -d $(KHAI) || { echo 'TAO_CORE has no khai/ folder (default ../tao-core): run git submodule update --init tao-core'; exit 1; }
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e "$(KHAI)[op]" -e ".[dev]"

test:
	.venv/bin/python -m pytest

lint:
	.venv/bin/lint-imports --config pyproject.toml

wheels:
	@rm -f dist/*.whl && mkdir -p dist
ifneq ($(UV),)
	$(UV) build --wheel --out-dir dist .
	$(UV) build --wheel --out-dir dist $(KHAI)
else
	@echo 'uv is not installed; building the wheels with $(PY) and pip.'
	$(PY) -m pip wheel --no-deps --disable-pip-version-check --wheel-dir dist . $(KHAI)
endif

image: wheels
	docker build --platform linux/$${ARCH:-amd64} -f docker/Dockerfile \
		--build-arg KHAI_DEPLOY_VERSION=$$($(VERSION_OF) pyproject.toml) \
		--build-arg KHAI_CORE_VERSION=$$(unzip -p dist/khai-*.whl '*/METADATA' | sed -n 's/^Version: //p') \
		--build-arg KHAI_CONTAINER_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/container.py' | $(CONTRACT_OF)) \
		--build-arg KHAI_CV_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/schema/packs.py' | $(CONTRACT_OF)) \
		-t $(KHAI_DEPLOY_IMAGE) .
	$(CHECK_IMAGE)

image-check:
	$(CHECK_IMAGE)

# Development on the base image itself (its TensorRT, CUDA, nvcc and Python), with the sources mounted:
# image-dev makes $(IMAGE_VENV) once (the base's Python with its site-packages, so its TensorRT, plus
# editable khai[op] and this project, pycuda built by the base's nvcc and the test tools); image-shell opens a shell
# there; image-test runs pytest there, the gpu tests included (PYTEST_ARGS narrows it).
image-dev:
	@test -d $(KHAI) || { echo 'TAO_CORE has no khai/ folder (default ../tao-core): run git submodule update --init tao-core'; exit 1; }
	$(IN_IMAGE) bash -c 'python3 -m venv --without-pip --system-site-packages $(IMAGE_VENV) && \
		$(IMAGE_VENV)/bin/python -m pip install -q -e "/khai[op]" -e ".[dev,cuda]" $(IMAGE_TEST_TOOLS) \
		"numpy==$$(python3 -c '"'"'import numpy; print(numpy.__version__)'"'"')"'

image-shell: TTY = -it
image-shell:
	$(IN_IMAGE) bash --rcfile $(IMAGE_VENV)/bin/activate

image-test:
	$(IN_IMAGE) $(IMAGE_VENV)/bin/python -m pytest $(PYTEST_ARGS)
