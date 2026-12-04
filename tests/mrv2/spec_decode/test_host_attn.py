# Copyright 2026 The Spyre-Inference Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from spyre_inference.v1.attention.backends.host_attn import (
    HostAttentionBackendImpl,
    HostAttentionMetadata,
)


def test_decode_gqa_matches_sdpa_reference():
    impl = HostAttentionBackendImpl(
        num_heads=2,
        head_size=2,
        scale=0.5,
        num_kv_heads=1,
        kv_cache_dtype="auto",
    )
    spec = SimpleNamespace(
        block_size=2, num_kv_heads=1, head_size=2, dtype=torch.float32
    )
    key_cache, value_cache = impl.allocate_pages(1, spec, torch.device("cpu"))

    # Token 0 is already in the page; the forward writes token 1 at slot 1.
    key_cache[0, 0] = torch.tensor([[1.0, 0.0]])
    value_cache[0, 0] = torch.tensor([[1.0, 0.0]])
    key = torch.tensor([[[0.0, 1.0]]])
    value = torch.tensor([[[0.0, 1.0]]])
    query = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]])
    output = torch.empty(1, 4)

    metadata = HostAttentionMetadata(
        num_actual_tokens=1,
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32),
        seq_lens=torch.tensor([2], dtype=torch.int32),
        block_table=torch.tensor([[0]], dtype=torch.int32),
        slot_mapping=torch.tensor([1], dtype=torch.int64),
        max_query_len=1,
    )
    impl.forward(
        None, query, key, value, (key_cache, value_cache), metadata, output
    )

    # Use expanded KV heads for the reference: enable_gqa itself is the broken
    # path on this CPU build, so it cannot be the oracle. The KV tensor is
    # [batch, kv_head, sequence, head].
    kv = torch.stack(
        [torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])], dim=0
    ).unsqueeze(0).unsqueeze(1)
    kv = kv.repeat_interleave(2, dim=1)
    expected = F.scaled_dot_product_attention(
        query.view(1, 2, 1, 2), kv, kv, scale=0.5
    ).reshape(1, 4)
    torch.testing.assert_close(output, expected)
