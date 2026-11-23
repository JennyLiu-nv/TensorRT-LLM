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

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

pytestmark = pytest.mark.cpu_only

_HELPER = (
    Path(__file__).resolve().parents[3]
    / "tests/integration/defs/perf"
    / "prepare_real_text_dataset.py"
)
_SPEC = importlib.util.spec_from_file_location("prepare_real_text_dataset", _HELPER)
dataset_helper = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dataset_helper)


class TextTokenizer:
    def encode(self, text, *, add_special_tokens):
        assert not add_special_tokens
        return list(text.encode("utf-8"))


def test_fixed_length_requests_use_distinct_real_articles():
    tokenizer = TextTokenizer()
    articles = ["First news article. " * 200, "Second news article. " * 200]
    rows = [{}, {"article": "short"}]
    rows.extend({"article": article} for article in articles)

    requests = list(dataset_helper.bench_requests(rows, tokenizer, 2048, 128, 2))

    assert len(requests) == 2
    for index, request in enumerate(requests):
        assert request == {
            "task_id": index,
            "input_ids": list(f"Summarize: {articles[index]}".encode("utf-8"))[:2048],
            "output_tokens": 128,
        }


def test_short_articles_are_rejected_instead_of_repeated():
    with pytest.raises(ValueError, match="requested 1, found 0"):
        list(dataset_helper.bench_requests([{"article": "short"}], TextTokenizer(), 2048, 128, 1))


def test_cli_writes_bench_jsonl(tmp_path, monkeypatch):
    article = "A real news article. " * 200

    def load_dataset(path, config, **kwargs):
        assert path == "/models/datasets/cnn_dailymail"
        assert config == "3.0.0"
        assert kwargs["split"] == "validation"
        assert kwargs["streaming"]
        return [{"article": article}]

    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda *a, **kw: TextTokenizer())
        ),
    )
    output = tmp_path / "dataset.jsonl"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(_HELPER),
            "--tokenizer",
            "/models/qwen",
            "--dataset",
            "/models/datasets/cnn_dailymail",
            "--output",
            str(output),
            "--input-len",
            "2048",
            "--output-len",
            "128",
            "--num-requests",
            "1",
        ],
    )

    dataset_helper.main()

    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert rows == [
        {
            "task_id": 0,
            "input_ids": list(f"Summarize: {article}".encode("utf-8"))[:2048],
            "output_tokens": 128,
        }
    ]
    assert not output.with_suffix(".jsonl.tmp").exists()
