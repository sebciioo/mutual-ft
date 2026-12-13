"""Metryki niezależne od GPU: wyciąganie odpowiedzi z GSM8K, distinct-n, długość.

Moduł nie importuje torcha, więc testy jednostkowe działają na każdym komputerze.
"""
from __future__ import annotations

import re

_NUM = r"-?\$?\s?\d[\d,]*(?:\.\d+)?"
_HASH_RE = re.compile(r"####\s*(" + _NUM + ")")
_ANSWER_IS_RE = re.compile(r"answer\s*(?:is|:)\s*:?\s*\**\s*(" + _NUM + ")", re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{\s*(" + _NUM + r")\s*\}")
_ANY_NUM_RE = re.compile(_NUM)
_CALC_RE = re.compile(r"<<[^>]*>>")


def normalize_number(s: str | None) -> str | None:
    """'1,234.00' -> '1234', '$5' -> '5', '-3.50' -> '-3.5'."""
    if s is None:
        return None
    s = s.replace(",", "").replace("$", "").replace(" ", "").rstrip(".")
    if s in ("", "-"):
        return None
    try:
        x = float(s)
    except ValueError:
        return None
    if x == int(x):
        return str(int(x))
    return repr(round(x, 6)).rstrip("0").rstrip(".")


def extract_answer(text: str | None) -> str | None:
    """Kolejność: '#### N' > 'answer is N' > \\boxed{N} > ostatnia liczba w tekście."""
    if not text:
        return None
    for regex in (_HASH_RE, _ANSWER_IS_RE, _BOXED_RE):
        found = regex.findall(text)
        if found:
            return normalize_number(found[-1])
    found = _ANY_NUM_RE.findall(text)
    return normalize_number(found[-1]) if found else None


def gsm8k_gold(answer_field: str) -> str:
    """Pole 'answer' z GSM8K kończy się '#### 72'."""
    return normalize_number(answer_field.split("####")[-1].strip())


def gsm8k_clean_solution(answer_field: str) -> str:
    """Rozwiązanie wzorcowe bez adnotacji kalkulatora <<48/2=24>> (do wariantu SPIN)."""
    body, _, final = answer_field.rpartition("####")
    body = _CALC_RE.sub("", body).strip()
    return f"{body}\n#### {final.strip()}"


def is_correct(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-6
    except ValueError:
        return False


def words(text: str) -> list[str]:
    return text.lower().split()


def distinct_n(texts: list[str], n: int) -> float:
    """Liczba unikalnych n-gramów / liczba wszystkich n-gramów (po całym korpusie).
    Liczone na słowach, żeby wynik nie zależał od tokenizera modelu."""
    total, uniq = 0, set()
    for t in texts:
        w = words(t)
        grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
        total += len(grams)
        uniq.update(grams)
    return len(uniq) / total if total else 0.0


def avg_words(texts: list[str]) -> float:
    return sum(len(words(t)) for t in texts) / len(texts) if texts else 0.0
