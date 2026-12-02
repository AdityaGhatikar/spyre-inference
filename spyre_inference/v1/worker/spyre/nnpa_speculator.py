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

"""MRV2 standalone AR speculator with the draft model on NNPA.

The target runs on Spyre. The draft model runs in a lazily started NNPA worker
and returns token ids only. The worker is a separate process because torch_nnpa
and torch_spyre cannot share PyTorch's single PrivateUse1 backend.
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.speculator import BaseSpeculator
from vllm.v1.worker.gpu.states import RequestState

logger = init_logger(__name__)


class _NnpaWorker:
    """Lazily started NNPA worker over stdin/stdout pipes."""

    def __init__(self, model: str, max_prompt_tokens: int) -> None:
        self.model = model
        self.max_prompt_tokens = max_prompt_tokens
        self._proc: subprocess.Popen[str] | None = None
        atexit.register(self.close)

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def _pythonpath(self) -> str:
        nnpa_path = os.environ.get("SPYRE_NNPA_PYTHONPATH")
        if not nnpa_path:
            raise RuntimeError(
                "SPYRE_NNPA_PYTHONPATH must point at the extracted torch_nnpa wheel"
            )
        current = os.environ.get("PYTHONPATH")
        return nnpa_path if not current else f"{nnpa_path}:{current}"

    def _ensure(self) -> None:
        if self._proc is not None:
            return

        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONPATH"] = self._pythonpath()

        command = [
            sys.executable,
            "-m",
            "spyre_inference.nnpa_draft.worker",
            "--model",
            self.model,
            "--dtype",
            os.environ.get("SPYRE_NNPA_DTYPE", "float16"),
            "--max-prompt-tokens",
            str(self.max_prompt_tokens),
        ]
        logger.info("Starting NNPA draft worker: %s", " ".join(command))
        self._proc = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )

    def generate(self, prompts: list[list[int]], k: int) -> list[list[int]]:
        self._ensure()
        assert self._proc is not None
        assert self._proc.stdin is not None
        assert self._proc.stdout is not None

        request = json.dumps({"prompts": prompts, "k": k})
        try:
            self._proc.stdin.write(request + "\n")
            self._proc.stdin.flush()
        except BrokenPipeError as exc:
            raise RuntimeError("NNPA draft worker closed its input") from exc

        while True:
            line = self._proc.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"NNPA draft worker exited with code {self._proc.poll()}"
                )
            if not line.startswith("RESP:"):
                print(line, end="", file=sys.stderr)
                continue
            response = json.loads(line[len("RESP:") :])
            if "error" in response:
                raise RuntimeError(
                    f"NNPA draft worker failed: {response['error']}\n"
                    f"{response.get('traceback', '')}"
                )
            return response["drafts"]


class _SpyreLocalWorker:
    """Draft model loaded in the vLLM worker and moved to Spyre."""

    def __init__(self, model: str, max_prompt_tokens: int) -> None:
        self.model = model
        self.max_prompt_tokens = max_prompt_tokens
        self._draft: Any = None

    def close(self) -> None:
        self._draft = None

    def generate(self, prompts: list[list[int]], k: int) -> list[list[int]]:
        if self._draft is None:
            from spyre_inference.nnpa_draft.hf_draft import DraftConfig, HFDraftModel

            logger.info("Loading draft model %s on Spyre", self.model)
            self._draft = HFDraftModel(
                DraftConfig(
                    model=self.model,
                    device="spyre",
                    dtype=torch.float16,
                    max_prompt_tokens=self.max_prompt_tokens,
                )
            )
        return self._draft.generate(prompts, k)


class SpyreNnpaSpeculator(BaseSpeculator):
    """Token-id-only speculator with a remote NNPA or local Spyre draft."""

    num_query_per_req = 1
    num_extra_query_per_req = 0

    def __init__(
        self,
        vllm_config: VllmConfig,
        device: torch.device,
        req_states: RequestState | None = None,
    ) -> None:
        spec = vllm_config.speculative_config
        assert spec is not None
        assert spec.draft_model_config is not None

        self.device = device
        self.req_states = req_states
        self.max_num_reqs = vllm_config.scheduler_config.max_num_seqs
        self.num_speculative_steps = int(spec.num_speculative_tokens)
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.max_prompt_tokens = int(
            os.environ.get(
                "SPYRE_NNPA_MAX_PROMPT_TOKENS",
                str(min(2048, self.max_model_len)),
            )
        )
        self.mode = os.environ.get("SPYRE_DRAFT_DEVICE", "nnpa").lower()
        if self.mode not in ("nnpa", "spyre"):
            raise ValueError("SPYRE_DRAFT_DEVICE must be 'nnpa' or 'spyre'")
        self._tp_group: Any = None
        self._tp_rank = 0
        self._tp_size = 1
        self._tp_src = 0

        self.draft_tokens = torch.zeros(
            (self.max_num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=device,
        )
        self.draft_token_confidence_probs = torch.zeros_like(
            self.draft_tokens, dtype=torch.float32
        )
        self.draft_logits: torch.Tensor | None = None
        self.supports_mm_inputs = False
        self.pcp_manager: Any = None

        model_path = spec.draft_model_config.model
        if not model_path:
            raise ValueError("SPYRE_DRAFT_DEVICE requires a draft model path")
        if self.mode == "nnpa" and not os.environ.get("SPYRE_NNPA_PYTHONPATH"):
            raise ValueError(
                "SPYRE_NNPA_PYTHONPATH must point at the extracted torch_nnpa wheel"
            )
        logger.info(
            "Draft device: %s; draft model: %s; k=%d",
            self.mode,
            model_path,
            self.num_speculative_steps,
        )
        if self.mode == "nnpa":
            self._worker: _NnpaWorker | _SpyreLocalWorker = _NnpaWorker(
                model_path, self.max_prompt_tokens
            )
        else:
            self._worker = _SpyreLocalWorker(model_path, self.max_prompt_tokens)

    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:
        pass

    def capture(self) -> None:
        pass

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        next_prefill_tokens: torch.Tensor,
        temperature: torch.Tensor,
        seeds: torch.Tensor,
        dp_sync_state: Any = None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs: tuple[list[torch.Tensor], torch.Tensor] | None = None,
        is_profile: bool = False,
        num_speculative_tokens: int | None = None,
    ) -> torch.Tensor:
        num_reqs = input_batch.num_reqs
        out = torch.zeros(
            (num_reqs, self.num_speculative_steps),
            dtype=torch.int64,
            device=self.device,
        )
        k = (
            self.num_speculative_steps
            if num_speculative_tokens is None
            else min(int(num_speculative_tokens), self.num_speculative_steps)
        )
        if dummy_run or k <= 0 or num_reqs == 0:
            return out

        tp_group, tp_rank, tp_size, tp_src = self._tp()
        if tp_size > 1 and tp_rank != 0:
            torch.distributed.broadcast(
                out, src=tp_src, group=tp_group.cpu_group
            )
            return out
        if self.req_states is None:
            raise RuntimeError("SpyreNnpaSpeculator requires RequestState")

        prompts, indices = self._build_prompts(input_batch, last_sampled)
        if prompts:
            drafts = self._worker.generate(prompts, k)
            for index, draft in zip(indices, drafts):
                values = [int(token) for token in draft[:k]]
                if values:
                    out[index, : len(values)] = torch.tensor(
                        values, dtype=torch.int64, device=self.device
                    )
        if tp_size > 1:
            torch.distributed.broadcast(
                out, src=tp_src, group=tp_group.cpu_group
            )
        return out

    def _tp(self) -> tuple[Any, int, int, int]:
        if self._tp_group is None:
            from vllm.distributed.parallel_state import get_tp_group

            group = get_tp_group()
            self._tp_group = group
            self._tp_rank = group.rank_in_group
            self._tp_size = group.world_size
            self._tp_src = group.ranks[0]
        return self._tp_group, self._tp_rank, self._tp_size, self._tp_src

    def _build_prompts(
        self,
        input_batch: InputBatch,
        last_sampled: torch.Tensor,
    ) -> tuple[list[list[int]], list[int]]:
        assert self.req_states is not None
        req_states = self.req_states
        idx_mapping = input_batch.idx_mapping.cpu().tolist()
        last_sampled_ids = last_sampled.reshape(-1).cpu().tolist()
        total_lens = req_states.total_len.gpu.cpu().tolist()
        prefill_lens = req_states.prefill_len.np.tolist()
        all_token_ids = req_states.all_token_ids.gpu

        prompts: list[list[int]] = []
        indices: list[int] = []
        for index, req_index in enumerate(idx_mapping[: input_batch.num_reqs]):
            total_len = int(total_lens[req_index])
            if total_len <= 0 or total_len >= self.max_model_len:
                continue
            prompt = all_token_ids[req_index, :total_len].cpu().tolist()
            if not prompt:
                continue
            last = int(last_sampled_ids[req_index])
            # A prefill chunk with no output yet has no sampled token to append.
            if (
                total_len > int(prefill_lens[req_index])
                and last >= 0
                and prompt[-1] != last
            ):
                prompt.append(last)
            prompts.append(prompt[-self.max_prompt_tokens :])
            indices.append(index)
        return prompts, indices

    def shutdown(self) -> None:
        self._worker.close()

    def update_max_model_len(self, max_model_len: int) -> None:
        self.max_model_len = max_model_len

    def reset_state(self) -> None:
        pass

    def add_request(self, req_index: int, new_req_data: Any) -> None:
        pass

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        pass
