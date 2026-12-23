# Deploy container: the operation container (khai.core.cv.container) for the deploy ops.
# The TensorRT version of the base decides which targets its engines run on.
ARG BASE=nvcr.io/nvidia/tensorrt:26.03-py3
FROM ${BASE}

ARG KHAI_DEPLOY_VERSION=0.1.0.dev0
ARG KHAI_CORE_VERSION=0.1.0.dev3
ARG KHAI_CONTAINER_CONTRACT
ARG KHAI_CV_CONTRACT
LABEL ai.nvidia.khai.container-contract="${KHAI_CONTAINER_CONTRACT}" \
      ai.nvidia.khai.domain="cv" \
      ai.nvidia.khai.stack="deploy" \
      ai.nvidia.khai.entrypoint="khai-op" \
      ai.nvidia.khai.domain.version="${KHAI_DEPLOY_VERSION}" \
      ai.nvidia.khai.core.version="${KHAI_CORE_VERSION}" \
      ai.nvidia.khai.cv.contract="${KHAI_CV_CONTRACT}"

WORKDIR /opt/khai
COPY dist/*.whl /wheels/
# pycuda is the ops' CUDA layer (compile reads the GPU's hardware profile through it). It builds against the
# base's CUDA toolkit, so the image installs the cuda extra, which the Makefile's image-dev installs the same.
RUN pip install --no-cache-dir --find-links /wheels "khai-deploy[ops,cuda]"

# KHAI_STACK: the stacks whose operations this image runs; KHAI_DECLARES: the stack whose gear
# declarations (step types, components, workflows) its describe document carries: its own repo's.
ENV KHAI_STACK=deploy \
    KHAI_DECLARES=deploy

ARG KHAI_UID=1000
RUN (id -u ${KHAI_UID} >/dev/null 2>&1 || useradd --create-home --uid ${KHAI_UID} khai) \
 && mkdir -p /khai/jobs /khai/data /khai/models /khai/cache /khai/sealed \
 && chown -R ${KHAI_UID} /khai
USER ${KHAI_UID}

ENTRYPOINT ["khai-op"]
CMD ["idle"]
