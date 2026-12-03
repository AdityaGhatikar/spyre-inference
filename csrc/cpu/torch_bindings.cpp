// Copyright 2026 The Spyre-Inference Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Portions adapted from vLLM (https://github.com/vllm-project/vllm),
// Copyright contributors to the vLLM project, Apache-2.0.

#include <optional>

#include <torch/all.h>
#include <torch/library.h>

#include "core/registration.h"

#ifdef SPYRE_HAS_ZDNN
bool zdnn_is_available();
at::Tensor zdnn_convert_weight_packed(const at::Tensor& weight,
                                      const std::optional<at::Tensor>& bias);
void zdnn_weight_packed_linear(at::Tensor& out, const at::Tensor& mat1,
                               const at::Tensor& packed, int64_t N);
#endif

void cpu_topp_sampling(torch::Tensor& logits, const torch::Tensor& p);
void cpu_topk_sampling(torch::Tensor& logits, const torch::Tensor& k);
void cpu_topk_topp_sampling(torch::Tensor& logits, const torch::Tensor& k,
                            const torch::Tensor& p);

// A fixed namespace rather than TORCH_EXTENSION_NAME: every ISA variant
// registers the same ops, and `_spyre_C` cannot collide with a vLLM `_C` build.
TORCH_LIBRARY(_spyre_C, ops) {
  // Top-k / top-p logit filters; mask in place to -inf.
  ops.def("cpu_topp_sampling(Tensor(a!) logits, Tensor p) -> ()");
  ops.impl("cpu_topp_sampling", torch::kCPU, &cpu_topp_sampling);
  ops.def("cpu_topk_sampling(Tensor(a!) logits, Tensor k) -> ()");
  ops.impl("cpu_topk_sampling", torch::kCPU, &cpu_topk_sampling);
  ops.def(
      "cpu_topk_topp_sampling(Tensor(a!) logits, Tensor k, Tensor p) -> ()");
  ops.impl("cpu_topk_topp_sampling", torch::kCPU, &cpu_topk_topp_sampling);

#ifdef SPYRE_HAS_ZDNN
  // NNPA linear layers: pack the [N, K] weight once, then run x [M, K] @ Wᵀ.
  ops.def("zdnn_is_available() -> bool");
  ops.impl("zdnn_is_available", c10::DispatchKey::BackendSelect,
           &zdnn_is_available);
  ops.impl("zdnn_is_available", torch::kCPU, &zdnn_is_available);
  ops.def("zdnn_convert_weight_packed(Tensor weight, Tensor? bias) -> Tensor");
  ops.impl("zdnn_convert_weight_packed", torch::kCPU,
           &zdnn_convert_weight_packed);
  ops.def(
      "zdnn_weight_packed_linear(Tensor(a0!) out, Tensor mat1, Tensor packed, "
      "int N) -> ()");
  ops.impl("zdnn_weight_packed_linear", torch::kCPU,
           &zdnn_weight_packed_linear);
#endif
}

REGISTER_EXTENSION(TORCH_EXTENSION_NAME)
