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

"""HuggingFace draft model shared by the Spyre and NNPA backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class DraftConfig:
    model: str
    device: str
    dtype: torch.dtype
    max_prompt_tokens: int = 2048


class HFDraftModel:
    """Lazily loaded causal LM used only to produce draft token ids.

    Unsupported ops may fall back to CPU; that is accepted for the POC. The
    only contract with vLLM is that this returns integer token ids.
    """

    def __init__(self, config: DraftConfig) -> None:
        self.config = config
        self.tokenizer: Any = None
        self.model: Any = None

    def load(self) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            self.config.model,
            trust_remote_code=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        tokenizer.truncation_side = "left"

        model = AutoModelForCausalLM.from_pretrained(
            self.config.model,
            dtype=self.config.dtype,
            trust_remote_code=True,
        )
        model.eval()
        model.to(self.config.device)

        self.tokenizer = tokenizer
        self.model = model

    def generate(self, prompts: list[list[int]], k: int) -> list[list[int]]:
        if k <= 0:
            return [[] for _ in prompts]
        if not prompts:
            return []
        if self.model is None:
            self.load()

        assert self.tokenizer is not None
        assert self.model is not None

        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None:
            pad_token_id = 0

        max_length = min(
            max(len(prompt) for prompt in prompts),
            self.config.max_prompt_tokens,
        )
        if max_length <= 0:
            return [[] for _ in prompts]
        input_ids = torch.full(
            (len(prompts), max_length),
            pad_token_id,
            dtype=torch.long,
        )
        attention_mask = torch.zeros(
            (len(prompts), max_length),
            dtype=torch.long,
        )
        for row, prompt in enumerate(prompts):
            prompt = prompt[-max_length:]
            length = len(prompt)
            input_ids[row, max_length - length :] = torch.tensor(
                prompt, dtype=torch.long
            )
            attention_mask[row, max_length - length :] = 1

        input_ids = input_ids.to(self.config.device)
        attention_mask = attention_mask.to(self.config.device)

        with torch.inference_mode():
            assert torch.is_inference_mode_enabled()
            output = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=k,
                do_sample=False,
                use_cache=True,
                pad_token_id=pad_token_id,
            )

        drafts = output[:, max_length:].tolist()
        return [[int(token) for token in row[:k]] for row in drafts]
