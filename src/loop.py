"""Krok 6: główna pętla rund (Algorytm 1 z dokumentacji) ze wznawianiem.

Struktura wyników (<output_dir>):
  config_used.yaml, splits.json, state.json, loop.log
  round_0/{A,B}/eval.json                        ewaluacja modeli wyjściowych
  round_t/generations.jsonl, generations_meta.json
  round_t/pairs_{A,B}.jsonl, judge_stats.json
  round_t/{A,B}/model/ adapter/ train_log.json train_summary.json eval.json
  round_t/timings.json
  round_t/_done/<krok>.json                      znaczniki ukończonych kroków

Wznawianie: state.json trzyma numer ostatniej ukończonej rundy i ścieżki aktualnych modeli,
a znaczniki _done/ pozwalają pominąć ukończone kroki przerwanej rundy (np. gdy padło
w trakcie treningu B, generowanie, sędzia i trening A nie są powtarzane).

    python -m src.loop --config configs/config.yaml
    python -m src.loop --config configs/config.yaml --rounds 3 --variant 2 --output_dir results/run_v2
"""
from __future__ import annotations

import copy
import shutil
from pathlib import Path

import yaml

from .common import (base_parser, config_from_args, ensure_dir, get_logger,
                     read_json, read_jsonl, save_yaml, write_json)
from .data import get_splits, sample_round_prompts


class Round:
    def __init__(self, root: Path, t: int):
        self.dir = ensure_dir(root / f"round_{t}")
        self.done_dir = ensure_dir(self.dir / "_done")
        tf = self.dir / "timings.json"
        self.timings = read_json(tf) if tf.exists() else {}

    def done(self, step: str):
        f = self.done_dir / f"{step}.json"
        return read_json(f) if f.exists() else None

    def mark(self, step: str, info: dict, seconds: float | None = None):
        write_json(self.done_dir / f"{step}.json", info)
        if seconds is not None:
            self.timings[step] = seconds
            write_json(self.dir / "timings.json", self.timings)


def _run_step(rnd: Round, step: str, fn, logger):
    import time
    info = rnd.done(step)
    if info is not None:
        logger.info(f"[{rnd.dir.name}] krok '{step}' już wykonany - pomijam")
        return info
    logger.info(f"[{rnd.dir.name}] krok '{step}'")
    t0 = time.time()
    info = fn() or {}
    rnd.mark(step, info, round(time.time() - t0, 1))
    return info


def _check_config(cfg: dict, out: Path, logger):
    f = out / "config_used.yaml"
    if f.exists():
        with open(f, encoding="utf-8") as fh:
            old = yaml.safe_load(fh)
        diff = [k for k in set(old) | set(cfg) if old.get(k) != cfg.get(k)]
        if diff:
            logger.warning(f"Config różni się od zapisanego w {f} w sekcjach {diff}. "
                           f"Wznawiam z NOWYM configiem (poprzedni -> config_used.prev.yaml).")
            shutil.copy(f, out / "config_used.prev.yaml")
    save_yaml(f, cfg)


def _with_eval_limits(cfg: dict, limits: dict) -> dict:
    out = copy.deepcopy(cfg)
    out["eval"]["limit"] = {task: limits[task] if limits[task] is not None else cfg["eval"]["limit"][task]
                            for task in cfg["eval"]["limit"]}
    return out


def _early_stop(cfg: dict, history: list[dict], logger) -> bool:
    es = cfg["loop"]["early_stopping"]
    if not es["enabled"] or len(history) < 2:
        return False
    metric, prev, cur = es["metric"], history[-2], history[-1]
    drops = {}
    for n in cur["metrics"]:
        if metric in cur["metrics"][n] and metric in prev["metrics"].get(n, {}):
            drops[n] = prev["metrics"][n][metric] - cur["metrics"][n][metric]
    if drops and all(d > es["max_drop"] for d in drops.values()):
        logger.warning(f"Early stopping: spadek {metric} = {drops} > {es['max_drop']}")
        return True
    return False


def run_loop(cfg: dict):
    from .evaluate import evaluate_model
    from .generate import run_generate
    from .judge import run_judge
    from .train import train_dpo

    out = ensure_dir(cfg["paths"]["output_dir"])
    logger = get_logger(log_file=out / "loop.log")
    _check_config(cfg, out, logger)
    train_pool, val = get_splits(cfg, out)
    logger.info(f"Pula treningowa: {len(train_pool)}, walidacja: {len(val)}")

    state_f = out / "state.json"
    if state_f.exists():
        state = read_json(state_f)
        logger.info(f"Wznawiam: ukończone rundy = {state['completed_rounds']}")
    else:
        state = {"completed_rounds": 0,
                 "models": {n: m["path"] for n, m in cfg["models"].items()},
                 "history": []}
        write_json(state_f, state)

    names = list(cfg["models"])
    seed = cfg["seed"]

    # ---------------- runda 0: modele wyjściowe
    if cfg["loop"]["eval_baseline"]:
        r0 = Round(out, 0)
        for n in names:
            done_by_cli = r0.dir / n / "eval.json"  # baseline policzony osobno przez src.evaluate
            if r0.done(f"eval_{n}") is None and done_by_cli.exists():
                r0.mark(f"eval_{n}", read_json(done_by_cli))
            _run_step(r0, f"eval_{n}", lambda n=n: evaluate_model(
                cfg["models"][n]["path"], r0.dir / n, cfg, val, logger,
                extra={"model": n, "round": 0, "eval_limit": cfg["eval"]["limit"]}), logger)

    # ---------------- rundy 1..T
    for t in range(state["completed_rounds"] + 1, cfg["loop"]["rounds"] + 1):
        rnd = Round(out, t)
        cur = dict(state["models"])
        prompts = sample_round_prompts(train_pool, cfg["data"]["prompts_per_round"], seed, t)

        _run_step(rnd, "generate", lambda: {"file": str(run_generate(
            cfg, prompts, cur, rnd.dir, seed + t, logger))}, logger)
        _run_step(rnd, "judge", lambda: run_judge(cfg, rnd.dir, logger), logger)

        new_models = dict(cur)
        for n in names:
            if n not in cfg["loop"]["train_models"]:
                continue

            def _train(n=n):
                pairs_f = rnd.dir / f"pairs_{n}.jsonl"
                n_pairs = len(read_jsonl(pairs_f))
                if n_pairs < cfg["judge"]["min_pairs"]:
                    logger.warning(f"Model {n}: tylko {n_pairs} par (< min_pairs) - bez treningu w rundzie {t}")
                    return {"skipped": True, "n_pairs": n_pairs, "model_dir": cur[n]}
                return train_dpo(cur[n], pairs_f, rnd.dir / n, cfg, seed + t, logger)

            info = _run_step(rnd, f"train_{n}", _train, logger)
            new_models[n] = info["model_dir"]

        # pełna ewaluacja w ostatniej rundzie, w pośrednich limity z eval.limit_intermediate
        last = t == cfg["loop"]["rounds"]
        ecfg = cfg if last else _with_eval_limits(cfg, cfg["eval"]["limit_intermediate"])
        metrics = {}
        for n in names:
            info = _run_step(rnd, f"eval_{n}", lambda n=n: evaluate_model(
                new_models[n], rnd.dir / n, ecfg, val, logger,
                extra={"model": n, "round": t, "eval_limit": ecfg["eval"]["limit"]}), logger)
            metrics[n] = info

        # zatwierdzenie rundy
        prev_models = state["models"]
        state["models"] = new_models
        state["completed_rounds"] = t
        state["history"].append({"round": t, "models": new_models, "metrics": metrics})
        write_json(state_f, state)
        logger.info(f"=== Runda {t} ukończona: {rnd.timings} ===")

        if cfg["loop"]["keep_models"] == "last":
            for n, p in prev_models.items():
                pp = Path(p)
                if pp.exists() and pp.is_relative_to(out) and p != new_models[n]:
                    shutil.rmtree(pp, ignore_errors=True)
                    logger.info(f"Usunięto stary model {pp}")

        if _early_stop(cfg, state["history"], logger):
            break
    logger.info("Pętla zakończona.")


def main():
    args = base_parser(__doc__).parse_args()
    run_loop(config_from_args(args))


if __name__ == "__main__":
    main()
