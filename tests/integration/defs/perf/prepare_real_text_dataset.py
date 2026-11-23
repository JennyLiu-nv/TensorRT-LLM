# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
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

"""Prepare fixed-length CNN/DailyMail inputs for trtllm-bench."""

import argparse
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def bench_requests(
    rows: Iterable[dict], tokenizer: Any, input_len: int, output_len: int, num_requests: int
) -> Iterator[dict]:
    if min(input_len, output_len, num_requests) <= 0:
        raise ValueError("Input/output lengths and request count must be positive")

    count = 0
    for row in rows:
        article = row.get("article")
        if not article:
            continue
        tokens = tokenizer.encode(f"Summarize: {article}", add_special_tokens=False)
        if len(tokens) < input_len:
            continue
        yield {
            "task_id": count,
            "input_ids": tokens[:input_len],
            "output_tokens": output_len,
        }
        count += 1
        if count == num_requests:
            return

    raise ValueError(
        f"Not enough CNN/DailyMail articles with at least {input_len} tokens: "
        f"requested {num_requests}, found {count}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--input-len", type=int, required=True)
    parser.add_argument("--output-len", type=int, required=True)
    parser.add_argument("--num-requests", type=int, required=True)
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, trust_remote_code=args.trust_remote_code
    )
    dataset = load_dataset(
        args.dataset, "3.0.0", split="validation", streaming=True, trust_remote_code=True
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            for request in bench_requests(
                dataset, tokenizer, args.input_len, args.output_len, args.num_requests
            ):
                stream.write(json.dumps(request) + "\n")
        temporary.replace(args.output)
    finally:
        temporary.unlink(missing_ok=True)
    print(
        f"Prepared {args.num_requests} CNN/DailyMail requests: "
        f"input={args.input_len}, output={args.output_len}; {args.output}"
    )


if __name__ == "__main__":
    main()
