"""Ładowanie GSM8K, podział na pulę treningową / walidację, losowanie promptów rundy."""
from __future__ import annotations

import random
from pathlib import Path

from .common import read_json, write_json
from .metrics import gsm8k_clean_solution, gsm8k_gold


def load_gsm8k(cfg: dict) -> list[dict]:
    from datasets import load_dataset
    d = cfg["data"]
    ds = load_dataset(d["dataset"], d["subset"], split=d["split"])
    return [
        {
            "id": f"{d['split']}-{i}",
            "question": ex["question"],
            "gold": gsm8k_gold(ex["answer"]),
            "gold_solution": gsm8k_clean_solution(ex["answer"]),
        }
        for i, ex in enumerate(ds)
    ]


def get_splits(cfg: dict, output_dir: str | Path) -> tuple[list[dict], list[dict]]:
    """Deterministyczny podział (ziarno z configu). Lista ID zapisywana w splits.json,
    więc po wznowieniu i przy zmianie wersji biblioteki podział się nie zmienia."""
    records = load_gsm8k(cfg)
    by_id = {r["id"]: r for r in records}
    split_file = Path(output_dir) / "splits.json"
    if split_file.exists():
        s = read_json(split_file)
    else:
        ids = sorted(by_id)
        random.Random(cfg["seed"]).shuffle(ids)
        n_val = cfg["data"]["n_validation"]
        s = {"validation": ids[:n_val], "train_pool": ids[n_val:]}
        write_json(split_file, s)
    return [by_id[i] for i in s["train_pool"]], [by_id[i] for i in s["validation"]]


def sample_round_prompts(train_pool: list[dict], n: int, seed: int, round_idx: int) -> list[dict]:
    rng = random.Random(seed * 1000 + round_idx)
    return rng.sample(train_pool, min(n, len(train_pool)))


def user_message(question: str, cfg: dict) -> str:
    return cfg["data"]["prompt_template"].format(question=question)


def chat(content: str) -> list[dict]:
    return [{"role": "user", "content": content}]
