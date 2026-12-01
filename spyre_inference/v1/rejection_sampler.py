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

"""Pure-PyTorch rejection sampler for Spyre.

vLLM's rejection sampler uses Triton kernels. Triton is not available on
s390x, so the kernels are non-subscriptable placeholders there. This module
implements the same token-level algorithm with plain PyTorch and replaces the
runner's sampler when speculative decoding is enabled.

The draft path carries token ids only. For the common greedy case this is a
direct argmax comparison; the non-greedy path follows vLLM's recovered-token
algorithm so warmup mixed batches also work.
"""

from __future__ import annotations

from dataclasses import replace

import torch

from vllm.v1.outputs import SamplerOutput
from vllm.v1.sample.metadata import SamplingMetadata
from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
from vllm.v1.sample.rejection_sampler import (
    MAX_SPEC_LEN,
    RejectionSampler,
    generate_uniform_probs,
)
from vllm.v1.spec_decode.metadata import SpecDecodeMetadata

_PLACEHOLDER_TOKEN_ID = -1
_GREEDY_TEMPERATURE = 0


def _expand_batch_to_tokens(
    x: torch.Tensor,
    cu_num_tokens: torch.Tensor,
    num_tokens: int,
    replace_from: int = 0,
    replace_to: int = 0,
) -> torch.Tensor:
    request_indices = torch.searchsorted(
        cu_num_tokens,
        torch.arange(num_tokens, dtype=cu_num_tokens.dtype),
        right=True,
    )
    expanded = x[request_indices]
    if replace_from != replace_to:
        expanded = torch.where(expanded == replace_from, replace_to, expanded)
    return expanded


def _apply_sampling_constraints(
    logits: torch.Tensor,
    cu_num_draft_tokens: torch.Tensor,
    sampling_metadata: SamplingMetadata,
) -> torch.Tensor:
    if sampling_metadata.all_greedy:
        return logits

    num_tokens = logits.shape[0]
    temperature = _expand_batch_to_tokens(
        sampling_metadata.temperature.cpu(),
        cu_num_draft_tokens,
        num_tokens,
        replace_from=_GREEDY_TEMPERATURE,
        replace_to=1,
    )
    logits.div_(temperature.unsqueeze(-1))

    top_k = None
    if sampling_metadata.top_k is not None:
        top_k = _expand_batch_to_tokens(
            sampling_metadata.top_k.cpu(),
            cu_num_draft_tokens,
            num_tokens,
        )
    top_p = None
    if sampling_metadata.top_p is not None:
        top_p = _expand_batch_to_tokens(
            sampling_metadata.top_p.cpu(),
            cu_num_draft_tokens,
            num_tokens,
        )
    return apply_top_k_top_p(logits, top_k, top_p)


def _sample_recovered_tokens(
    num_draft_tokens: list[int],
    cu_num_draft_tokens: torch.Tensor,
    draft_token_ids: torch.Tensor,
    draft_probs: torch.Tensor | None,
    target_probs: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    use_fp64_gumbel: bool,
) -> torch.Tensor:
    batch_size = len(num_draft_tokens)
    vocab_size = target_probs.shape[-1]
    q_dtype = torch.float64 if use_fp64_gumbel else torch.float32
    q = torch.empty((batch_size, vocab_size), dtype=q_dtype)
    q.exponential_()
    for index, generator in sampling_metadata.generators.items():
        if num_draft_tokens[index] > 0:
            q[index].exponential_(generator=generator)
    inv_q = q.reciprocal()

    recovered = torch.empty_like(draft_token_ids)
    for request_index, num_draft in enumerate(num_draft_tokens):
        start = 0 if request_index == 0 else int(cu_num_draft_tokens[request_index - 1])
        for pos in range(num_draft):
            token_index = start + pos
            if draft_probs is None:
                probs = target_probs[token_index].clone()
                draft_id = int(draft_token_ids[token_index])
                if draft_id >= 0:
                    probs[draft_id] = 0
            else:
                probs = torch.clamp(
                    target_probs[token_index] - draft_probs[token_index],
                    min=0,
                )
            recovered[token_index] = int(torch.argmax(probs * inv_q[request_index]))
    return recovered


def _rejection_sample(
    draft_token_ids: torch.Tensor,
    num_draft_tokens: list[int],
    max_spec_len: int,
    cu_num_draft_tokens: torch.Tensor,
    draft_probs: torch.Tensor | None,
    target_logits: torch.Tensor,
    bonus_token_ids: torch.Tensor,
    sampling_metadata: SamplingMetadata,
    synthetic_mode: bool,
    synthetic_conditional_rates: torch.Tensor | None,
    use_fp64_gumbel: bool,
) -> torch.Tensor:
    batch_size = len(num_draft_tokens)
    num_tokens = draft_token_ids.shape[0]
    cpu = torch.device("cpu")

    draft_ids = draft_token_ids.cpu().tolist()
    cu_num_draft = cu_num_draft_tokens.cpu().tolist()
    bonus_ids = bonus_token_ids.cpu().tolist()
    target_logits = target_logits.float().cpu()

    if sampling_metadata.all_greedy:
        is_greedy = [True] * batch_size
    else:
        is_greedy = (
            (sampling_metadata.temperature == _GREEDY_TEMPERATURE).cpu().tolist()
        )

    uniform_probs = None
    if synthetic_mode or not sampling_metadata.all_greedy:
        uniform_probs = generate_uniform_probs(
            num_tokens,
            num_draft_tokens,
            sampling_metadata.generators,
            cpu,
        ).tolist()

    target_argmax = target_logits.argmax(dim=-1).tolist()
    target_probs = target_logits.softmax(dim=-1, dtype=torch.float32)
    draft_probs_cpu = draft_probs.float().cpu() if draft_probs is not None else None

    recovered_token_ids = None
    if not sampling_metadata.all_greedy:
        recovered_token_ids = _sample_recovered_tokens(
            num_draft_tokens,
            cu_num_draft_tokens.cpu(),
            draft_token_ids.cpu(),
            draft_probs_cpu,
            target_probs,
            sampling_metadata,
            use_fp64_gumbel,
        ).tolist()

    synthetic_rates = (
        synthetic_conditional_rates.cpu().tolist()
        if synthetic_conditional_rates is not None
        else None
    )

    output = [
        [_PLACEHOLDER_TOKEN_ID] * (max_spec_len + 1) for _ in range(batch_size)
    ]
    for request_index in range(batch_size):
        start = 0 if request_index == 0 else cu_num_draft[request_index - 1]
        num_draft = num_draft_tokens[request_index]
        rejected = False

        for pos in range(num_draft):
            token_index = start + pos
            draft_id = draft_ids[token_index]

            if is_greedy[request_index]:
                if synthetic_mode:
                    assert uniform_probs is not None
                    assert synthetic_rates is not None
                    accepted = (
                        uniform_probs[token_index] < synthetic_rates[pos]
                        and draft_id >= 0
                    )
                    token_id = draft_id if accepted else target_argmax[token_index]
                    rejected = not accepted
                else:
                    token_id = target_argmax[token_index]
                    rejected = draft_id != target_argmax[token_index]
            else:
                if draft_id < 0:
                    accepted = False
                elif synthetic_mode:
                    assert uniform_probs is not None
                    assert synthetic_rates is not None
                    accepted = uniform_probs[token_index] < synthetic_rates[pos]
                elif draft_probs_cpu is None:
                    accepted = (
                        target_probs[token_index, draft_id].item()
                        >= uniform_probs[token_index]
                    )
                else:
                    draft_prob = draft_probs_cpu[token_index, draft_id].item()
                    target_prob = target_probs[token_index, draft_id].item()
                    accepted = (
                        draft_prob > 0
                        and target_prob / draft_prob
                        >= uniform_probs[token_index]
                    )

                if accepted:
                    token_id = draft_id
                else:
                    rejected = True
                    assert recovered_token_ids is not None
                    token_id = recovered_token_ids[token_index]

            output[request_index][pos] = int(token_id)
            if rejected:
                break

        if not rejected:
            bonus = bonus_ids[request_index]
            output[request_index][num_draft] = int(
                bonus[0] if isinstance(bonus, list) else bonus
            )

    return torch.tensor(output, dtype=torch.int32)


class SpyreRejectionSampler(RejectionSampler):
    """Rejection sampler with no Triton kernels."""

    def forward(
        self,
        metadata: SpecDecodeMetadata,
        draft_probs: torch.Tensor | None,
        logits: torch.Tensor,
        sampling_metadata: SamplingMetadata,
    ) -> SamplerOutput:
        assert metadata.max_spec_len <= MAX_SPEC_LEN

        logits_cpu = logits.float().cpu()
        bonus_logits = logits_cpu[metadata.bonus_logits_indices.cpu()]
        bonus_sampler_output = self.sampler(
            logits=bonus_logits,
            sampling_metadata=replace(
                sampling_metadata,
                max_num_logprobs=-1,
            ),
            predict_bonus_token=True,
            logprobs_mode_override="processed_logits"
            if self.is_processed_logprobs_mode
            else "raw_logits",
        )
        bonus_token_ids = bonus_sampler_output.sampled_token_ids

        target_logits = logits_cpu[metadata.target_logits_indices.cpu()]
        target_logits = self.apply_logits_processors(
            target_logits,
            sampling_metadata,
            metadata,
        )
        target_logits = _apply_sampling_constraints(
            target_logits,
            metadata.cu_num_draft_tokens.cpu(),
            sampling_metadata,
        )

        output_token_ids = _rejection_sample(
            metadata.draft_token_ids,
            metadata.num_draft_tokens,
            metadata.max_spec_len,
            metadata.cu_num_draft_tokens,
            draft_probs,
            target_logits,
            bonus_token_ids,
            sampling_metadata,
            synthetic_mode=self.synthetic_mode,
            synthetic_conditional_rates=self.synthetic_conditional_rates,
            use_fp64_gumbel=self.use_fp64_gumbel,
        )

        if (
            sampling_metadata.max_num_logprobs is not None
            and sampling_metadata.max_num_logprobs >= 0
        ):
            raise NotImplementedError(
                "Spyre speculative decoding does not support logprobs"
            )

        return SamplerOutput(
            sampled_token_ids=output_token_ids,
            logprobs_tensors=None,
        )
