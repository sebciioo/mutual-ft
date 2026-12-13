"""Krok 3: oba modele odpowiadają na te same prompty.

Wynik: <round_dir>/generations.jsonl - SAMA treść odpowiedzi (bez chat template),
bo modele mają różne tokenizery; szablon nakłada dopiero DPOTrainer danego modelu.
Dodatkowo generations_meta.json z przepustowością (prompty/min) na danym GPU.

Samodzielnie (pomiar przepustowości T4):
    python -m src.generate --config configs/config.yaml --n 64 --out results/gen_test
"""
from __future__ import annotations

import time
from pathlib import Path

from .common import (base_parser, config_from_args, device, ensure_dir, free_memory,
                     get_logger, load_model, load_tokenizer, seed_everything,
                     write_json, write_jsonl)
from .data import chat, get_splits, sample_round_prompts, user_message


def generate_texts(model_path: str, user_msgs: list[str], gcfg: dict, seed: int,
                   logger) -> tuple[list[list[str]], dict]:
    """Zwraca listę długości len(user_msgs); każdy element to k odpowiedzi."""
    import torch

    k = gcfg["k"]
    sample = gcfg["temperature"] > 0
    if k > 1 and not sample:
        raise ValueError("k > 1 wymaga temperature > 0 (przy greedy odpowiedzi byłyby identyczne)")

    seed_everything(seed)
    tok = load_tokenizer(model_path, padding_side="left")
    model = load_model(model_path, gcfg["dtype"])
    model.eval()

    texts = [tok.apply_chat_template(chat(m), tokenize=False, add_generation_prompt=True)
             for m in user_msgs]
    # sortowanie po długości = mniej paddingu; potem przywracamy kolejność
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    results: list[list[str] | None] = [None] * len(texts)
    n_new_tokens = 0
    gen_kwargs = dict(max_new_tokens=gcfg["max_new_tokens"], do_sample=sample,
                      num_return_sequences=k, pad_token_id=tok.pad_token_id)
    if sample:
        gen_kwargs.update(temperature=gcfg["temperature"], top_p=gcfg["top_p"])

    t0 = time.time()
    bs = gcfg["batch_size"]
    for start in range(0, len(order), bs):
        idx = order[start:start + bs]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to(device())
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        new = out[:, enc["input_ids"].shape[1]:]
        n_new_tokens += int((new != tok.pad_token_id).sum())
        decoded = tok.batch_decode(new, skip_special_tokens=True)
        for j, i in enumerate(idx):
            results[i] = [d.strip() for d in decoded[j * k:(j + 1) * k]]
        logger.info(f"  [{Path(model_path).name}] {min(start + bs, len(order))}/{len(order)}")
    secs = time.time() - t0

    del model
    free_memory()
    stats = {
        "seconds": round(secs, 1),
        "prompts_per_min": round(len(texts) / secs * 60, 2) if secs else None,
        "responses_per_min": round(len(texts) * k / secs * 60, 2) if secs else None,
        "new_tokens_per_sec": round(n_new_tokens / secs, 1) if secs else None,
        "n_prompts": len(texts), "k": k, "device": device(),
    }
    return results, stats


def run_generate(cfg: dict, prompts: list[dict], model_paths: dict[str, str],
                 out_dir: str | Path, seed: int, logger) -> Path:
    out_dir = ensure_dir(out_dir)
    msgs = [user_message(p["question"], cfg) for p in prompts]
    responses, meta = {}, {}
    for name, path in model_paths.items():
        logger.info(f"Generowanie: model {name} ({path}), {len(msgs)} promptów, k={cfg['generation']['k']}")
        responses[name], meta[name] = generate_texts(path, msgs, cfg["generation"], seed, logger)
        logger.info(f"  -> {meta[name]['prompts_per_min']} promptów/min")
    rows = [{
        "id": p["id"], "question": p["question"], "prompt": msgs[i],
        "gold": p["gold"], "gold_solution": p["gold_solution"],
        "responses": {name: responses[name][i] for name in model_paths},
    } for i, p in enumerate(prompts)]
    out = out_dir / "generations.jsonl"
    write_jsonl(out, rows)
    write_json(out_dir / "generations_meta.json", meta)
    return out


def main():
    p = base_parser(__doc__)
    p.add_argument("--n", type=int, required=True, help="liczba promptów")
    p.add_argument("--out", required=True, help="katalog wyjściowy")
    p.add_argument("--round", type=int, default=1, help="numer rundy (ziarno losowania)")
    args = p.parse_args()
    cfg = config_from_args(args)
    logger = get_logger()
    pool, _ = get_splits(cfg, ensure_dir(cfg["paths"]["output_dir"]))
    prompts = sample_round_prompts(pool, args.n, cfg["seed"], args.round)
    paths = {name: m["path"] for name, m in cfg["models"].items()}
    out = run_generate(cfg, prompts, paths, args.out, cfg["seed"] + args.round, logger)
    # szacunek czasu generowania w pełnej rundzie (data.prompts_per_round) na tym GPU
    from .common import read_json
    meta = read_json(Path(out).parent / "generations_meta.json")
    n_round = cfg["data"]["prompts_per_round"]
    total = 0.0
    for name, m in meta.items():
        mins = n_round / m["prompts_per_min"]
        total += mins
        logger.info(f"Szacunek: model {name}, {n_round} promptów x k={m['k']} -> ok. {mins:.0f} min")
    logger.info(f"Szacunek generowania w rundzie: ok. {total:.0f} min (+ trening + ewaluacja; "
                f"czas ewaluacji -> gsm8k/seconds w eval.json z rundy 0)")


if __name__ == "__main__":
    main()
