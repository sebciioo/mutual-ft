"""Kroki 2 i 7: ewaluacja modelu.

1. Benchmarki przez lm-evaluation-harness [13] (GSM8K [12], MMLU [11]); każde zadanie osobno,
   bo liczba shotów jest per zadanie. Surowy wynik -> lm_eval_<task>.json.
2. Metryki na odłożonym zbiorze walidacyjnym (greedy): dokładność sędzią-regułą,
   średnia długość (słowa), distinct-n -> kontrola degradacji (rozdz. 3.5).

Podsumowanie (płaski słownik "zadanie/metryka" -> wartość) trafia do eval.json.

Baseline (krok 2):
    python -m src.evaluate --config configs/config.yaml --model A --out results/run_v1/round_0/A
Model po rundzie:
    python -m src.evaluate --config configs/config.yaml --model A \
        --model_path results/run_v1/round_1/A/model --out results/run_v1/round_1/A
"""
from __future__ import annotations

import inspect
import time
from pathlib import Path

from .common import (base_parser, config_from_args, ensure_dir, get_logger, write_json,
                     write_jsonl)
from .data import get_splits, user_message
from .metrics import avg_words, distinct_n, extract_answer, is_correct


def _scalar_metrics(d: dict) -> dict:
    return {k: v for k, v in d.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}


def run_lm_eval(model_path: str, out_dir: Path, cfg: dict, logger) -> dict:
    import lm_eval

    ecfg = cfg["eval"]
    seed = cfg["seed"]
    summary: dict[str, float] = {}
    sig = inspect.signature(lm_eval.simple_evaluate).parameters
    for task in ecfg["tasks"]:
        kw = dict(
            model="hf",
            model_args=f"pretrained={model_path},dtype={ecfg['dtype']}",
            tasks=[task],
            num_fewshot=ecfg["num_fewshot"][task],
            limit=ecfg["limit"][task],
            batch_size=ecfg["batch_size"],
            apply_chat_template=ecfg["apply_chat_template"],
            fewshot_as_multiturn=ecfg["fewshot_as_multiturn"],
            log_samples=False,
            random_seed=seed, numpy_random_seed=seed, torch_random_seed=seed,
            fewshot_random_seed=seed,
        )
        kw = {k: v for k, v in kw.items() if k in sig}
        logger.info(f"lm-eval: {task} ({ecfg['num_fewshot'][task]}-shot, limit={ecfg['limit'][task]}) "
                    f"dla {model_path}")
        t0 = time.time()
        res = lm_eval.simple_evaluate(**kw)
        secs = round(time.time() - t0, 1)
        raw = {k: res.get(k) for k in ("results", "groups", "n-samples", "configs", "versions")}
        raw["seconds"] = secs
        write_json(out_dir / f"lm_eval_{task}.json", raw)
        # zagregowany wynik zadania/grupy (mmlu to grupa 57 dziedzin)
        top = (res.get("groups") or {}).get(task) or res["results"].get(task, {})
        # zapisujemy też stderr (np. "acc_stderr,none") - potrzebny w tabelach jako ±
        for metric, val in _scalar_metrics(top).items():
            summary[f"{task}/{metric}"] = val
        summary[f"{task}/seconds"] = secs
        logger.info(f"  {task}: { {m: v for m, v in summary.items() if m.startswith(task)} }")
    return summary


def run_validation(model_path: str, val: list[dict], out_dir: Path, cfg: dict, logger) -> dict:
    from .generate import generate_texts

    msgs = [user_message(r["question"], cfg) for r in val]
    outs, gstats = generate_texts(model_path, msgs, cfg["eval"]["validation_generation"],
                                  cfg["seed"], logger)
    texts = [o[0] for o in outs]
    correct = [is_correct(extract_answer(t), r["gold"]) for t, r in zip(texts, val)]
    write_jsonl(out_dir / "val_generations.jsonl",
                [{"id": r["id"], "gold": r["gold"], "pred": extract_answer(t), "correct": c, "response": t}
                 for r, t, c in zip(val, texts, correct)])
    n = len(correct)
    p = sum(correct) / n
    m = {"val/accuracy": p, "val/accuracy_stderr": (p * (1 - p) / (n - 1)) ** 0.5 if n > 1 else 0.0,
         "val/avg_words": avg_words(texts),
         # sanity check fp16 (Qwen trenowany w bf16): puste odpowiedzi / brak liczby = podejrzane
         "val/empty_frac": sum(len(t.split()) < cfg["judge"]["min_words"] for t in texts) / n,
         "val/no_answer_frac": sum(extract_answer(t) is None for t in texts) / n,
         "val/seconds": gstats["seconds"]}
    san = cfg["eval"]["sanity"]
    if m["val/empty_frac"] > san["max_empty_frac"] or m["val/no_answer_frac"] > san["max_no_answer_frac"]:
        logger.warning(f"Podejrzane odpowiedzi ({model_path}): puste={m['val/empty_frac']:.0%}, "
                       f"bez liczby={m['val/no_answer_frac']:.0%}. Sprawdźcie val_generations.jsonl "
                       f"(możliwe NaN/bełkot w fp16 - spróbujcie --set eval.validation_generation.dtype=float32).")
    for n in cfg["eval"]["distinct_n"]:
        m[f"val/distinct_{n}"] = distinct_n(texts, n)
    logger.info(f"  walidacja: {m}")
    return m


def evaluate_model(model_path: str, out_dir: str | Path, cfg: dict, val: list[dict], logger,
                   extra: dict | None = None) -> dict:
    out_dir = ensure_dir(out_dir)
    metrics = dict(extra or {})
    metrics["model_path"] = model_path
    if cfg["eval"]["validation_metrics"]:
        metrics.update(run_validation(model_path, val, out_dir, cfg, logger))
    if cfg["eval"]["run_lm_eval"]:
        metrics.update(run_lm_eval(model_path, out_dir, cfg, logger))
    write_json(out_dir / "eval.json", metrics)
    return metrics


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", required=True, help="A lub B")
    p.add_argument("--model_path", default=None, help="ścieżka do scalonego modelu (domyślnie z configu)")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = config_from_args(args)
    _, val = get_splits(cfg, ensure_dir(cfg["paths"]["output_dir"]))
    path = args.model_path or cfg["models"][args.model]["path"]
    evaluate_model(path, args.out, cfg, val, get_logger(), extra={"model": args.model})


if __name__ == "__main__":
    main()
