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

"""vLLM custom-class proposer with a selectable draft device.

The target model stays on Spyre. The draft model runs either

  * on NNPA, in a lazily started worker process reached over stdin/stdout
    pipes, or
  * on Spyre, in the vLLM worker process.

Only integer token ids cross the worker pipe. Hidden states never do.

The process boundary is required, not a transport choice: torch-nnpa and
torch-spyre both rename PyTorch's single PrivateUse1 backend. Lazy import
defers that failure but cannot remove it. The pipe is simply the no-socket
transport for the required boundary.

Select the backend with the vLLM ``--draft-device`` flag (which sets
``SPYRE_DRAFT_DEVICE``).
"""

from __future__ import annotations

import atexit
import json
import os
import subprocess
import sys
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_DEFAULT_NNPA_SITE = "/home/senuser/nnpa-site"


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

    def _pythonpath(self) -> str | None:
        configured = os.environ.get("SPYRE_NNPA_PYTHONPATH")
        if configured is None and os.path.isdir(_DEFAULT_NNPA_SITE):
            configured = _DEFAULT_NNPA_SITE
        if not configured:
            return None
        current = os.environ.get("PYTHONPATH")
        return configured if not current else f"{configured}:{current}"

    def _ensure(self) -> None:
        if self._proc is not None:
            return

        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env["PYTHONUNBUFFERED"] = "1"
        pythonpath = self._pythonpath()
        if pythonpath is not None:
            env["PYTHONPATH"] = pythonpath

        command = [
            sys.executable,
            "-m",
            "spyre_inference.spec_decode.nnpa_service",
            "--model",
            self.model,
            "--dtype",
            os.environ.get("SPYRE_DRAFT_DTYPE", "float16"),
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
                return_code = self._proc.poll()
                raise RuntimeError(
                    f"NNPA draft worker exited with code {return_code}"
                )
            if not line.startswith("RESP:"):
                # torch-nnpa fallback markers and worker logs.
                print(line, end="", file=sys.stderr)
                continue
            response = json.loads(line[len("RESP:") :])
            if "error" in response:
                raise RuntimeError(
                    f"NNPA draft worker failed: {response['error']}\n"
                    f"{response.get('traceback', '')}"
                )
            return response["drafts"]


class _SpyreBackend:
    """Draft model loaded in the vLLM worker and moved to Spyre."""

    def __init__(self, model: str, max_prompt_tokens: int) -> None:
        self.model = model
        self.max_prompt_tokens = max_prompt_tokens
        self._draft: Any = None

    def generate(self, prompts: list[list[int]], k: int) -> list[list[int]]:
        if self._draft is None:
            import torch

            from spyre_inference.spec_decode.hf_draft import DraftConfig, HFDraftModel

            dtype = getattr(torch, os.environ.get("SPYRE_DRAFT_DTYPE", "float16"))
            logger.info("Loading draft model %s on Spyre", self.model)
            self._draft = HFDraftModel(
                DraftConfig(
                    model=self.model,
                    device="spyre",
                    dtype=dtype,
                    max_prompt_tokens=self.max_prompt_tokens,
                )
            )
        return self._draft.generate(prompts, k)


class SpyreDraftProposer:
    """Custom-class proposer invoked by vLLM with token ids only."""

    def __init__(self, vllm_config: Any) -> None:
        spec = vllm_config.speculative_config
        if spec is None or spec.num_speculative_tokens is None:
            raise ValueError("SpyreDraftProposer requires a speculative config")

        self.num_speculative_tokens = int(spec.num_speculative_tokens)
        self.max_model_len = int(vllm_config.model_config.max_model_len)
        self.max_prompt_tokens = int(
            os.environ.get(
                "SPYRE_DRAFT_MAX_PROMPT_TOKENS",
                str(min(2048, self.max_model_len)),
            )
        )
        self.device = os.environ.get("SPYRE_DRAFT_DEVICE", "spyre").lower()
        self.model = os.environ.get("SPYRE_DRAFT_MODEL")
        if not self.model:
            raise ValueError(
                "SPYRE_DRAFT_MODEL is not set; pass --draft-device with "
                "--speculative-config method='draft_model'"
            )

        if self.device == "nnpa":
            self._backend: _NnpaWorker | _SpyreBackend = _NnpaWorker(
                self.model, self.max_prompt_tokens
            )
        elif self.device == "spyre":
            self._backend = _SpyreBackend(self.model, self.max_prompt_tokens)
        else:
            raise ValueError(
                f"SPYRE_DRAFT_DEVICE={self.device!r} is not 'nnpa' or 'spyre'"
            )

        logger.info(
            "Draft device: %s; draft model: %s; k=%d",
            self.device,
            self.model,
            self.num_speculative_tokens,
        )
        logger.warning_once(
            "Draft token ids must use the target model's vocabulary. "
            "Use a draft checkpoint with the same tokenizer as the target."
        )

    def propose(
        self,
        sampled_token_ids: Any,
        num_tokens_no_spec: Any,
        token_ids_cpu: Any,
        slot_mappings: Any = None,
    ) -> list[list[int]]:
        if hasattr(sampled_token_ids, "tolist"):
            sampled_token_ids = sampled_token_ids.tolist()

        prompts: list[list[int]] = []
        indices: list[int] = []
        for index, sampled in enumerate(sampled_token_ids):
            if hasattr(sampled, "tolist"):
                sampled = sampled.tolist()
            sampled_ids = [int(token) for token in sampled]
            if not sampled_ids or any(token < 0 for token in sampled_ids):
                continue

            num_tokens = int(num_tokens_no_spec[index])
            if num_tokens <= 0 or num_tokens >= self.max_model_len:
                continue

            prompt = [int(token) for token in token_ids_cpu[index, :num_tokens]]
            if not prompt:
                continue
            # `num_tokens_no_spec` normally already includes the accepted
            # tokens. Append them only when they are not the prompt tail.
            if (
                len(prompt) < len(sampled_ids)
                or prompt[-len(sampled_ids) :] != sampled_ids
            ):
                prompt.extend(sampled_ids)
            prompts.append(prompt[-self.max_prompt_tokens :])
            indices.append(index)

        if not prompts:
            return [[] for _ in sampled_token_ids]

        drafts = self._backend.generate(prompts, self.num_speculative_tokens)
        result: list[list[int]] = [[] for _ in sampled_token_ids]
        for index, draft in zip(indices, drafts):
            result[index] = [int(token) for token in draft[: self.num_speculative_tokens]]
        return result
