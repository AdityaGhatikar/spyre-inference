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

"""NNPA draft worker.

Runs in a separate interpreter because torch_nnpa and torch_spyre cannot share
PyTorch's single PrivateUse1 backend. The parent writes JSON lines to stdin and
reads ``RESP:`` JSON lines from stdout; other stdout lines are logs or torch-nnpa
fallback markers.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import torch  # noqa: E402
import torch_nnpa  # noqa: E402, F401

from spyre_inference.nnpa_draft.hf_draft import (  # noqa: E402
    DraftConfig,
    HFDraftModel,
)


def serve_stdio(model: str, dtype: str, max_prompt_tokens: int) -> None:
    draft = HFDraftModel(
        DraftConfig(
            model=model,
            device="nnpa",
            dtype=getattr(torch, dtype),
            max_prompt_tokens=max_prompt_tokens,
        )
    )
    print("nnpa draft worker ready", file=sys.stderr, flush=True)

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            drafts = draft.generate(request["prompts"], int(request["k"]))
            response = {"drafts": drafts}
        except Exception as exc:  # noqa: BLE001 - report to the parent
            response = {
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
        print("RESP:" + json.dumps(response), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    args = parser.parse_args()
    serve_stdio(args.model, args.dtype, args.max_prompt_tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
