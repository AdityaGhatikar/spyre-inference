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

"""Plain-PyTorch paged attention for the host-resident NNPA draft.

vLLM is built with ``VLLM_TARGET_DEVICE=empty`` on this platform, so the CPU
attention backend's ``_C`` kernels are unavailable. The draft only needs a small
paged KV cache on the host, so this backend writes K/V by slot and runs SDPA per
request. It deliberately supports one page layout, ``LBHNC``, and no CUDA graphs.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
import torch.nn.functional as F
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout


@dataclass
class HostAttentionMetadata:
    num_actual_tokens: int
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    max_query_len: int
    causal: bool = True


class HostAttentionMetadataBuilder(AttentionMetadataBuilder[HostAttentionMetadata]):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> HostAttentionMetadata:
        return HostAttentionMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            query_start_loc=common_attn_metadata.query_start_loc,
            seq_lens=common_attn_metadata.seq_lens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            max_query_len=common_attn_metadata.max_query_len,
            causal=bool(common_attn_metadata.causal)
            if isinstance(common_attn_metadata.causal, bool)
            else True,
        )


class HostAttentionBackendImpl(AttentionImpl[HostAttentionMetadata]):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int | None = None,
        alibi_slopes: list[float] | None = None,
        sliding_window: int | None = None,
        kv_cache_dtype: str = "auto",
        logits_soft_cap: float | None = None,
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
    ) -> None:
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("HostAttentionBackendImpl supports decoder attention")
        if alibi_slopes is not None or logits_soft_cap is not None or sinks is not None:
            raise NotImplementedError("HostAttentionBackendImpl supports plain decoder attention")
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads or num_heads
        self.sliding_window = sliding_window
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name

    @classmethod
    def allocate_pages(
        cls, num_blocks: int, spec: AttentionSpec, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        shape = (num_blocks, spec.num_kv_heads, spec.block_size, spec.head_size)
        return (
            torch.zeros(shape, dtype=spec.dtype),
            torch.zeros(shape, dtype=spec.dtype),
        )

    @classmethod
    def view_pages(
        cls,
        pages: tuple[torch.Tensor, torch.Tensor],
        num_blocks: int,
        spec: AttentionSpec,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        expected = (num_blocks, spec.num_kv_heads, spec.block_size, spec.head_size)
        if tuple(pages[0].shape) != expected:
            raise ValueError(
                f"host KV pages {tuple(pages[0].shape)} cannot be viewed as {expected}"
            )
        return pages

    def forward(
        self,
        layer,
        query: torch.Tensor,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        kv_cache: tuple[torch.Tensor, torch.Tensor],
        attn_metadata: HostAttentionMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if attn_metadata is None:
            return output
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("Host attention does not fuse output quantization")

        key_cache, value_cache = kv_cache
        num_tokens = attn_metadata.num_actual_tokens
        if key is not None and value is not None:
            slots = attn_metadata.slot_mapping[:num_tokens].long()
            valid = slots >= 0
            if valid.any():
                key_cache.view(-1, self.num_kv_heads, self.head_size).index_copy_(
                    0, slots[valid], key[:num_tokens][valid].to(key_cache.dtype)
                )
                value_cache.view(-1, self.num_kv_heads, self.head_size).index_copy_(
                    0, slots[valid], value[:num_tokens][valid].to(value_cache.dtype)
                )

        qsl = attn_metadata.query_start_loc.cpu().tolist()
        seq_lens = attn_metadata.seq_lens.cpu().tolist()
        block_table = attn_metadata.block_table
        block_size = key_cache.shape[2]
        repeat = self.num_heads // self.num_kv_heads
        for req in range(len(seq_lens)):
            start, end = int(qsl[req]), int(qsl[req + 1])
            query_len = end - start
            if query_len <= 0:
                continue
            seq_len = int(seq_lens[req])
            blocks = block_table[req, : (seq_len + block_size - 1) // block_size].long()
            k = key_cache.index_select(0, blocks).reshape(-1, self.num_kv_heads, self.head_size)
            v = value_cache.index_select(0, blocks).reshape(-1, self.num_kv_heads, self.head_size)
            window_start = 0
            if self.sliding_window and self.sliding_window > 0:
                window_start = max(0, seq_len - self.sliding_window)
            k = k[window_start:seq_len].transpose(0, 1)
            v = v[window_start:seq_len].transpose(0, 1)
            effective_seq = seq_len - window_start
            q = query[start:end].view(query_len, self.num_heads, self.head_size).transpose(0, 1)
            if repeat > 1:
                k = k.repeat_interleave(repeat, dim=0)
                v = v.repeat_interleave(repeat, dim=0)
            # CPU SDPA does not take fp16 on every build; the draft is small, so
            # widen the attention math and cast the result back.
            if q.dtype == torch.float16:
                q, k, v = q.float(), k.float(), v.float()
            if query_len == 1:
                attended = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
            elif query_len == effective_seq:
                attended = F.scaled_dot_product_attention(
                    q, k, v, scale=self.scale, is_causal=True
                )
            else:
                mask = torch.ones(
                    query_len, effective_seq, dtype=torch.bool, device=q.device
                ).tril(diagonal=effective_seq - query_len)
                attended = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=mask, scale=self.scale
                )
            output[start:end] = attended.to(output.dtype).transpose(0, 1).reshape(
                query_len, self.num_heads * self.head_size
            )
        return output


class HostAttentionBackend(AttentionBackend):
    forward_includes_kv_cache_update = True
    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ]

    @staticmethod
    def get_name() -> str:
        return "SPYRE_HOST_ATTN"

    @staticmethod
    def get_impl_cls() -> type[HostAttentionBackendImpl]:
        return HostAttentionBackendImpl

    @staticmethod
    def get_builder_cls() -> type[HostAttentionMetadataBuilder]:
        return HostAttentionMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec=None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(1)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBHNC,)

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER
