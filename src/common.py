"""Wspólne narzędzia: konfiguracja (YAML + CLI), I/O, logowanie, ładowanie modeli.

Wszystkie hiperparametry pochodzą z configu - w kodzie nie ma wartości domyślnych
dla parametrów eksperymentu (wymóg zaliczenia projektu).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import os
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import yaml

# Skróty CLI -> ścieżka w configu (wygoda, np. --rounds 3)
SHORTCUTS = {
    "rounds": "loop.rounds",
    "prompts": "data.prompts_per_round",
    "variant": "loop.variant",
    "output_dir": "paths.output_dir",
    "k": "generation.k",
    "seed": "seed",
}


# ----------------------------------------------------------------------------- config
def deep_merge(base: dict, other: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in (other or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def set_by_path(cfg: dict, dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def get_by_path(cfg: dict, dotted: str) -> Any:
    node = cfg
    for k in dotted.split("."):
        node = node[k]
    return node


def load_config(paths: list[str], overrides: list[str] | None = None) -> dict:
    cfg: dict = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"--set oczekuje klucz=wartość, dostałem: {ov}")
        key, raw = ov.split("=", 1)
        set_by_path(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", nargs="+", required=True,
                   help="plik(i) YAML, łączone po kolei")
    p.add_argument("--set", action="append", default=[], metavar="KLUCZ=WARTOŚĆ",
                   help="nadpisanie dowolnego pola, np. --set train.beta=0.2")
    for name, path in SHORTCUTS.items():
        p.add_argument(f"--{name}", default=None, help=f"skrót do --set {path}=...")
    return p


def config_from_args(args: argparse.Namespace) -> dict:
    overrides = list(args.set)
    for name, path in SHORTCUTS.items():
        val = getattr(args, name, None)
        if val is not None:
            overrides.append(f"{path}={val}")
    cfg = load_config(args.config, overrides)
    cfg["loop"]["variant"] = str(cfg["loop"]["variant"])
    return cfg


# ----------------------------------------------------------------------------- I/O
def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str | Path, obj: Any) -> None:
    """Zapis atomowy (tmp + rename) - bezpieczny przy przerwaniu sesji Colaba."""
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_yaml(path: str | Path, obj: Any) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, allow_unicode=True, sort_keys=False)


# ----------------------------------------------------------------------------- misc
def get_logger(name: str = "mutual", log_file: str | Path | None = None) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S")
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(fmt)
        logger.addHandler(h)
    if log_file is not None:
        ensure_dir(Path(log_file).parent)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(fh)
    return logger


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def free_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def torch_dtype(name: str):
    import torch
    return {"float16": torch.float16, "bfloat16": torch.bfloat16,
            "float32": torch.float32}[name]


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(path: str, padding_side: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = padding_side
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path: str, dtype_name: str):
    from transformers import AutoModelForCausalLM
    dtype = torch_dtype(dtype_name)
    if device() == "cpu":
        dtype = torch_dtype("float32")  # fp16 na CPU jest wolne/niestabilne
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
    return model.to(device())


@contextmanager
def timed(store: dict, key: str):
    t0 = time.time()
    try:
        yield
    finally:
        store[key] = round(time.time() - t0, 1)
