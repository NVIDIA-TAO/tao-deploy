// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Test plugin for the deploy ops (tests/ops/conftest.py builds it with nvcc for the GPU's SM): KhaiScale v1,
// an IPluginV2DynamicExt computing y = 2 * x in FP32 or FP16, registered with REGISTER_TENSORRT_PLUGIN.
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cstring>
#include <string>
#include <vector>

using namespace nvinfer1;

namespace khai_check {
const char* kName = "KhaiScale";
const char* kVersion = "1";

template <typename T>
__global__ void khai_scale_kernel(const T* x, T* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i] + x[i];
}

class KhaiScale : public IPluginV2DynamicExt {
 public:
  KhaiScale() = default;
  IPluginV2DynamicExt* clone() const noexcept override { auto* p = new KhaiScale(); p->setPluginNamespace(ns_.c_str()); return p; }
  DimsExprs getOutputDimensions(int32_t, const DimsExprs* in, int32_t, IExprBuilder&) noexcept override { return in[0]; }
  bool supportsFormatCombination(int32_t pos, const PluginTensorDesc* io, int32_t, int32_t) noexcept override {
    bool ok = io[pos].format == TensorFormat::kLINEAR &&
              (io[pos].type == DataType::kFLOAT || io[pos].type == DataType::kHALF);
    return pos == 0 ? ok : ok && io[pos].type == io[0].type;
  }
  void configurePlugin(const DynamicPluginTensorDesc*, int32_t, const DynamicPluginTensorDesc*, int32_t) noexcept override {}
  size_t getWorkspaceSize(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) const noexcept override { return 0; }
  int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* inputs, void* const* outputs,
                  void*, cudaStream_t stream) noexcept override {
    int n = 1;
    for (int i = 0; i < in[0].dims.nbDims; ++i) n *= in[0].dims.d[i];
    int block = 256, grid = (n + block - 1) / block;
    if (in[0].type == DataType::kHALF)
      khai_scale_kernel<<<grid, block, 0, stream>>>(static_cast<const __half*>(inputs[0]), static_cast<__half*>(outputs[0]), n);
    else
      khai_scale_kernel<<<grid, block, 0, stream>>>(static_cast<const float*>(inputs[0]), static_cast<float*>(outputs[0]), n);
    return cudaGetLastError() == cudaSuccess ? 0 : 1;
  }
  DataType getOutputDataType(int32_t, const DataType* types, int32_t) const noexcept override { return types[0]; }
  const char* getPluginType() const noexcept override { return kName; }
  const char* getPluginVersion() const noexcept override { return kVersion; }
  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t initialize() noexcept override { return 0; }
  void terminate() noexcept override {}
  size_t getSerializationSize() const noexcept override { return 0; }
  void serialize(void*) const noexcept override {}
  void destroy() noexcept override { delete this; }
  void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
  const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }

 private:
  std::string ns_;
};

class KhaiScaleCreator : public IPluginCreator {
 public:
  KhaiScaleCreator() { fc_.nbFields = 0; fc_.fields = nullptr; }
  const char* getPluginName() const noexcept override { return kName; }
  const char* getPluginVersion() const noexcept override { return kVersion; }
  const PluginFieldCollection* getFieldNames() noexcept override { return &fc_; }
  IPluginV2* createPlugin(const char*, const PluginFieldCollection*) noexcept override { auto* p = new KhaiScale(); p->setPluginNamespace(ns_.c_str()); return p; }
  IPluginV2* deserializePlugin(const char*, const void*, size_t) noexcept override { auto* p = new KhaiScale(); p->setPluginNamespace(ns_.c_str()); return p; }
  void setPluginNamespace(const char* ns) noexcept override { ns_ = ns; }
  const char* getPluginNamespace() const noexcept override { return ns_.c_str(); }

 private:
  PluginFieldCollection fc_;
  std::string ns_;
};
}  // namespace khai_check

using khai_check::KhaiScaleCreator;
REGISTER_TENSORRT_PLUGIN(KhaiScaleCreator);
