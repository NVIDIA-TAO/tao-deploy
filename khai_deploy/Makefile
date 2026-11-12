# khai-deploy: the deploy part of the model gear — gear rules for the host, ops for the deploy container.
# tao-core is a sibling checkout until its commits are pushed: TAO_CORE names it (this folder sits
# one level below the repository root, so the default is ../../tao-khai); its khai/ folder is the
# `khai` project.
TAO_CORE ?= ../../tao-khai
KHAI = $(TAO_CORE)/khai
PY ?= python3.12
VERSION_OF = sed -n 's/^version = "\(.*\)"/\1/p'
CONTRACT_OF = sed -n 's/^CONTRACT_VERSION = \([0-9][0-9]*\).*/\1/p'

.PHONY: dev test lint wheels image
dev:
	@test -d $(KHAI) || { echo 'TAO_CORE is not a checkout of tao-khai (default ../../tao-khai)'; exit 1; }
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e "$(KHAI)[op]" -e ".[dev]"

test:
	.venv/bin/python -m pytest

lint:
	.venv/bin/lint-imports --config pyproject.toml

wheels:
	@mkdir -p dist
	uv build --wheel --out-dir dist .
	uv build --wheel --out-dir dist $(KHAI)

image: wheels
	docker build --platform linux/$${ARCH:-amd64} -f docker/Dockerfile \
		--build-arg KHAI_DEPLOY_VERSION=$$($(VERSION_OF) pyproject.toml) \
		--build-arg KHAI_CORE_VERSION=$$(unzip -p dist/khai-*.whl '*/METADATA' | sed -n 's/^Version: //p') \
		--build-arg KHAI_CONTAINER_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/container.py' | $(CONTRACT_OF)) \
		--build-arg KHAI_CV_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/schema/packs.py' | $(CONTRACT_OF)) \
		-t khai-deploy:dev .
