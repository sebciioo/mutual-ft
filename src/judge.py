"""Krok 4: sędzia-reguła dla GSM8K i budowa par preferencji.

Wejście: generations.jsonl. Wyjście:
  pairs_A.jsonl, pairs_B.jsonl  - pary w formacie konwersacyjnym TRL (prompt/chosen/rejected)
  judge_stats.json              - tabela: A dobrze/B źle, B dobrze/A źle, oba dobrze, oba źle,
                                  odrzucone przez filtry, liczba par na model

Pary są krzyżowe: przy k odpowiedziach na model każda poprawna odpowiedź zwycięzcy jest
łączona z każdą błędną odpowiedzią przegranego (k x k porównań, nie tylko A_i z B_i), a potem
losowane jest co najwyżej judge.max_pairs_per_prompt par na prompt. Kategorie w judge_stats.json
liczą więc PORÓWNANIA (k*k na prompt, np. 16 przy k=4), a nie prompty.

Warianty (rozdz. 3.1 dokumentacji):
  "1"    zwycięzca uczy obu: ta sama para (zwycięzca, przegrany) trafia do A i do B
  "2"    uczenie od partnera: A dostaje pary, w których wygrał B (chosen=y_B, rejected=y_A)
         i odwrotnie
  "spin" samodzielny SPIN [4]: chosen = rozwiązanie wzorcowe z GSM8K, rejected = własna odpowiedź

Samodzielnie:
    python -m src.judge --config configs/config.yaml --round_dir results/gen_test
"""
from __future__ import annotations

import random
from pathlib import Path

from .common import base_parser, config_from_args, get_logger, read_jsonl, write_json, write_jsonl
from .data import chat
from .metrics import extract_answer, is_correct, words

CATEGORIES = ("A_only", "B_only", "both_correct", "both_wrong")


def _pair(prompt: str, chosen: str, rejected: str, meta: dict) -> dict:
    return {"prompt": chat(prompt),
            "chosen": [{"role": "assistant", "content": chosen}],
            "rejected": [{"role": "assistant", "content": rejected}],
            "meta": meta}


def _passes_filters(chosen: str, rejected: str, jcfg: dict) -> str | None:
    """Zwraca nazwę filtra, który odrzucił parę, albo None."""
    lc, lr = len(words(chosen)), len(words(rejected))
    if min(lc, lr) < jcfg["min_words"]:
        return "too_short"
    if max(lc, lr) / max(1, min(lc, lr)) > jcfg["max_length_ratio"]:
        return "length_ratio"
    if chosen.strip() == rejected.strip():
        return "identical"
    return None


def judge_rule(records: list[dict], cfg: dict) -> tuple[dict[str, list[dict]], dict]:
    """Pary krzyżowe: każda poprawna odpowiedź zwycięzcy x każda błędna przegranego
    (k x k porównań na prompt, nie tylko A_i z B_i). Po filtrach i deduplikacji losujemy
    co najwyżej judge.max_pairs_per_prompt par na prompt, żeby jeden prompt nie dominował."""
    jcfg, variant = cfg["judge"], str(cfg["loop"]["variant"])
    names = list(cfg["models"])  # ["A", "B"]
    if variant not in ("1", "2", "spin"):
        raise ValueError(f"Nieznany wariant: {variant}")
    limit = jcfg["max_pairs_per_prompt"]
    pairs: dict[str, list[dict]] = {n: [] for n in names}
    cat = {c: 0 for c in CATEGORIES}
    filtered: dict[str, int] = {}
    correct = {n: 0 for n in names}
    n_resp = {n: 0 for n in names}
    candidates_total = {n: 0 for n in names}
    prompts_with_pairs = {n: 0 for n in names}

    def reject(why, n):
        # wariant 1: obaj dostają te same kandydatury - liczymy odrzucenia raz, nie 2x
        if variant != "1" or n == names[0]:
            filtered[why] = filtered.get(why, 0) + 1

    for rec in records:
        gold = rec["gold"]
        resp = rec["responses"]
        verdict = {n: [is_correct(extract_answer(y), gold) for y in resp[n]] for n in names}
        for n in names:
            correct[n] += sum(verdict[n])
            n_resp[n] += len(verdict[n])

        # tabela kategorii: wszystkie porównania krzyżowe (A_i, B_j)
        for a_ok in verdict["A"]:
            for b_ok in verdict["B"]:
                cat["both_correct" if a_ok and b_ok else "both_wrong" if not (a_ok or b_ok)
                    else "A_only" if a_ok else "B_only"] += 1

        # kandydaci na pary dla każdego trenowanego modelu: (chosen, rejected, meta)
        cand: dict[str, list[tuple]] = {n: [] for n in names}
        if variant == "spin":
            for n in names:
                for i, y in enumerate(resp[n]):
                    cand[n].append((rec["gold_solution"], y, {"sample": i, "own_correct": verdict[n][i]}))
        else:
            cross = []  # (zwycięzca, przegrany, y_w, y_l, i, j)
            for w, l in (("A", "B"), ("B", "A")):
                for i, y_w in enumerate(resp[w]):
                    if not verdict[w][i]:
                        continue
                    for j, y_l in enumerate(resp[l]):
                        if not verdict[l][j]:
                            cross.append((w, l, y_w, y_l, i, j))
            for w, l, y_w, y_l, i, j in cross:
                meta = {"winner": w, "i": i, "j": j}
                if variant == "1":
                    for n in names:
                        cand[n].append((y_w, y_l, meta))
                else:  # "2": przegrany uczy się od partnera
                    cand[l].append((y_w, y_l, meta))

        rng = random.Random(f"{cfg['seed']}-{rec['id']}")
        shared = None
        for n in names:
            kept, seen = [], set()
            for c, r, meta in cand[n]:
                why = _passes_filters(c, r, jcfg)
                if why:
                    reject(why, n)
                    continue
                key = (c.strip(), r.strip())
                if jcfg["dedupe"] and key in seen:
                    reject("duplicate", n)
                    continue
                seen.add(key)
                kept.append((c, r, meta))
            candidates_total[n] += len(kept)
            if len(kept) > limit:
                # wariant 1: ta sama próbka par dla obu modeli
                if variant == "1" and shared is not None:
                    kept = shared
                else:
                    kept = rng.sample(kept, limit)
                    shared = kept
            if kept:
                prompts_with_pairs[n] += 1
            for c, r, meta in kept:
                pairs[n].append(_pair(rec["prompt"], c, r, {"id": rec["id"], **meta}))

    total = sum(cat.values())
    stats = {
        "variant": variant, "n_prompts": len(records), "n_comparisons": total,
        "categories": cat,
        "categories_pct": {c: round(100 * v / total, 2) if total else 0 for c, v in cat.items()},
        "decisive_pct": round(100 * (cat["A_only"] + cat["B_only"]) / total, 2) if total else 0,
        "filtered": filtered,
        "candidates_after_filters": candidates_total,
        "dropped_by_prompt_limit": {n: candidates_total[n] - len(pairs[n]) for n in names},
        "prompts_with_pairs": prompts_with_pairs,
        "train_accuracy": {n: round(correct[n] / n_resp[n], 4) if n_resp[n] else 0 for n in names},
        "n_pairs": {n: len(pairs[n]) for n in names},
    }
    return pairs, stats


def judge_llm(records, cfg):
    raise NotImplementedError(
        "Sędzia-LLM (ocena w obu kolejnościach, Qwen2.5-1.5B-Instruct) - plan na etap IV.")


def run_judge(cfg: dict, round_dir: str | Path, logger) -> dict:
    round_dir = Path(round_dir)
    records = read_jsonl(round_dir / "generations.jsonl")
    jt = cfg["judge"]["type"]
    pairs, stats = {"rule": judge_rule, "llm": judge_llm}[jt](records, cfg)
    for n, rows in pairs.items():
        write_jsonl(round_dir / f"pairs_{n}.jsonl", rows)
    write_json(round_dir / "judge_stats.json", stats)
    logger.info(f"Sędzia ({jt}): kategorie={stats['categories']}, "
                f"pary={stats['n_pairs']}, odrzucone={stats['filtered']}")
    return stats


def main():
    p = base_parser(__doc__)
    p.add_argument("--round_dir", required=True, help="katalog z generations.jsonl")
    args = p.parse_args()
    run_judge(config_from_args(args), args.round_dir, get_logger())


if __name__ == "__main__":
    main()
