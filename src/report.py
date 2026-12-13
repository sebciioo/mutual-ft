"""Krok 7: tabele (LaTeX + CSV) i wykresy (PNG) generowane z plików wyników.
Żadnych zrzutów ekranu - wszystko do \\input{} / \\includegraphics{} w dokumentacji.

    python -m src.report --config configs/config.yaml --runs results/run_v1 [results/run_spin ...]

Wyjście (<report.out_dir>):
  summary.csv                       wszystkie metryki: run, runda, model
  tables/baseline_vs_literature.tex nasz wynik obok literatury (round_0)
  tables/judge_<run>.tex            kategorie sędziego i liczba par po rundach
  tables/rounds_<run>.tex           metryki po rundach
  tables/timings_<run>.tex          czasy kroków rundy
  plots/<run>_<metryka>.png         metryka po rundach (A vs B)
  plots/<run>_dpo_round<t>.png      krzywe DPO: loss i rewards/margins
"""
from __future__ import annotations

import csv
import re
from pathlib import Path

import yaml

from .common import base_parser, config_from_args, ensure_dir, read_json

LABELS = {
    "gsm8k/exact_match,flexible-extract": "GSM8K (flexible) [%]",
    "gsm8k/exact_match,strict-match": "GSM8K (strict) [%]",
    "mmlu/acc,none": "MMLU [%]",
    "val/accuracy": "Walidacja: dokładność [%]",
    "val/avg_words": "Śr. długość [słowa]",
    "val/distinct_1": "distinct-1",
    "val/distinct_2": "distinct-2",
    "val/distinct_3": "distinct-3",
}
PERCENT = ("gsm8k/exact_match", "mmlu/acc", "val/accuracy")


def stderr_key(metric: str) -> str:
    """'gsm8k/exact_match,strict-match' -> 'gsm8k/exact_match_stderr,strict-match',
    'val/accuracy' -> 'val/accuracy_stderr' (konwencja lm-eval)."""
    if "," in metric:
        name, filt = metric.split(",", 1)
        return f"{name}_stderr,{filt}"
    return f"{metric}_stderr"


def _fmt(metric: str, v, se=None) -> str:
    if v is None or v == "":
        return "--"
    if isinstance(v, (int, float)) and metric.startswith(PERCENT):
        if isinstance(se, (int, float)):
            return f"{100 * v:.1f} ± {100 * se:.1f}"
        return f"{100 * v:.1f}"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _tex_escape(s: str) -> str:
    return re.sub(r"([_%&#$])", r"\\\1", str(s))


def _tex_table(header: list[str], rows: list[list[str]], caption: str, label: str) -> str:
    cols = "l" + "r" * (len(header) - 1)
    lines = [r"\begin{table}[h]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
             rf"\begin{{tabular}}{{{cols}}}", r"\hline",
             " & ".join(_tex_escape(h) for h in header) + r" \\", r"\hline"]
    lines += [" & ".join(_tex_escape(c).replace("±", r"$\pm$") for c in r) + r" \\" for r in rows]
    lines += [r"\hline", r"\end{tabular}", r"\end{table}", ""]
    return "\n".join(lines)


def collect(run: Path) -> list[dict]:
    rows = []
    for rd in sorted(run.glob("round_*"), key=lambda p: int(p.name.split("_")[1])):
        t = int(rd.name.split("_")[1])
        for mdir in sorted(p for p in rd.iterdir() if p.is_dir() and not p.name.startswith("_")):
            ef = mdir / "eval.json"
            if ef.exists():
                rows.append({"run": run.name, "round": t, "model": mdir.name, **read_json(ef)})
    return rows


def _plot_rounds(rows, run, metric, cfg, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 3.2))
    plotted = False
    markers = {"A": "o", "B": "s"}
    for m in sorted({r["model"] for r in rows}):
        pts = [(r["round"], r[metric], r.get(stderr_key(metric))) for r in rows
               if r["model"] == m and r.get(metric) is not None]
        if not pts:
            continue
        xs, ys, ses = zip(*sorted(pts, key=lambda q: q[0]))
        scale = 100 if metric.startswith(PERCENT) else 1
        ys = [scale * y for y in ys]
        yerr = [scale * e if isinstance(e, (int, float)) else 0 for e in ses]
        name = cfg["models"].get(m, {}).get("name", m)
        ax.errorbar(xs, ys, yerr=yerr if any(yerr) else None, marker=markers.get(m, "o"), lw=2, ms=7,
                    capsize=3, elinewidth=1, color=cfg["report"]["colors"].get(m), label=f"{m}: {name}")
        ax.annotate(f"{ys[-1]:.1f}" if abs(ys[-1]) >= 1 else f"{ys[-1]:.3f}", (xs[-1], ys[-1]),
                    textcoords="offset points", xytext=(6, 0), va="center", fontsize=8)
        plotted = True
    if not plotted:
        plt.close(fig)
        return
    ax.set_xlabel("Runda (0 = model wyjściowy)")
    ax.set_ylabel(LABELS.get(metric, metric))
    ax.set_xticks(sorted({r["round"] for r in rows}))
    ax.grid(alpha=0.3, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    safe = re.sub(r"[^A-Za-z0-9]+", "_", metric).strip("_")
    fig.savefig(out / f"{run}_{safe}.png", dpi=cfg["report"]["dpi"])
    plt.close(fig)


def _plot_dpo(run_dir: Path, cfg, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for rd in sorted(run_dir.glob("round_*")):
        logs = {m.name: read_json(m / "train_log.json") for m in sorted(rd.iterdir())
                if (m / "train_log.json").exists()}
        if not logs:
            continue
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        for (key, title), ax in zip([("loss", "Strata DPO"), ("rewards/margins", "rewards/margins")], axes):
            for m, log in logs.items():
                pts = [(e["step"], e[key]) for e in log if key in e and "step" in e]
                if pts:
                    xs, ys = zip(*pts)
                    ax.plot(xs, ys, lw=2, color=cfg["report"]["colors"].get(m),
                            label=f"{m}: {cfg['models'].get(m, {}).get('name', m)}")
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Krok optymalizacji")
            ax.grid(alpha=0.3, lw=0.5)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
        axes[0].legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(out / f"{run_dir.name}_dpo_{rd.name}.png", dpi=cfg["report"]["dpi"])
        plt.close(fig)


def main():
    p = base_parser(__doc__)
    p.add_argument("--runs", nargs="+", required=True, help="katalogi output_dir przebiegów")
    args = p.parse_args()
    cfg = config_from_args(args)
    out = ensure_dir(cfg["report"]["out_dir"])
    tdir, pdir = ensure_dir(out / "tables"), ensure_dir(out / "plots")
    metrics = cfg["report"]["metrics"]

    all_rows = []
    for run in map(Path, args.runs):
        rows = collect(run)
        all_rows += rows
        if not rows:
            print(f"[report] brak wyników w {run}")
            continue

        # metryki po rundach
        present = [m for m in metrics if any(r.get(m) is not None for r in rows)]
        def _lim(r):  # ile zadań GSM8K-test w tej ewaluacji (rundy pośrednie mogą być na podzbiorze)
            v = (r.get("eval_limit") or {}).get("gsm8k")
            return "pełny" if v is None else str(v)
        trows = [[str(r["round"]), r["model"], _lim(r)] + [_fmt(m, r.get(m), r.get(stderr_key(m))) for m in present]
                 for r in rows]
        (tdir / f"rounds_{run.name}.tex").write_text(_tex_table(
            ["Runda", "Model", "GSM8K: zadań"] + [LABELS.get(m, m) for m in present], trows,
            f"Wyniki po rundach ({_tex_escape(run.name)})", f"tab:rounds_{run.name}"), encoding="utf-8")
        for m in present:
            _plot_rounds(rows, run.name, m, cfg, pdir)

        # sędzia
        jrows = []
        for rd in sorted(run.glob("round_*"), key=lambda p: int(p.name.split("_")[1])):
            jf = rd / "judge_stats.json"
            if jf.exists():
                s = read_json(jf)
                c = s["categories"]
                jrows.append([rd.name.split("_")[1], str(s["n_comparisons"]),
                              str(c["A_only"]), str(c["B_only"]), str(c["both_correct"]),
                              str(c["both_wrong"]), str(sum(s["filtered"].values())),
                              str(max(s.get("dropped_by_prompt_limit", {"-": 0}).values())),
                              str(s["n_pairs"].get("A", 0)), str(s["n_pairs"].get("B", 0)),
                              f"{100 * s['train_accuracy']['A']:.1f}", f"{100 * s['train_accuracy']['B']:.1f}"])
        if jrows:
            (tdir / f"judge_{run.name}.tex").write_text(_tex_table(
                ["Runda", "Porównań", "A dobrze/B źle", "B dobrze/A źle", "Oba dobrze", "Oba źle",
                 "Odrzucone (filtry)", "Ponad limit/prompt", "Pary A", "Pary B", "Acc A [%]", "Acc B [%]"], jrows,
                f"Wyniki sędziego-reguły ({_tex_escape(run.name)}). Kategorie liczą porównania krzyżowe "
                f"$k \\times k$ na prompt, a nie prompty", f"tab:judge_{run.name}"), encoding="utf-8")

        # czasy
        timings = {}
        for rd in sorted(run.glob("round_*"), key=lambda p: int(p.name.split("_")[1])):
            tf = rd / "timings.json"
            if tf.exists():
                timings[rd.name.split("_")[1]] = read_json(tf)
        if timings:
            keys = []  # suma kluczy ze wszystkich rund, w kolejności pierwszego wystąpienia
            for tm in timings.values():
                keys += [k for k in tm if k not in keys]
            tm_rows = [[t] + [f"{tm[k] / 60:.1f}" if k in tm else "--" for k in keys]
                       + [f"{sum(tm.values()) / 60:.1f}"] for t, tm in timings.items()]
            (tdir / f"timings_{run.name}.tex").write_text(_tex_table(
                ["Runda"] + keys + ["Razem"], tm_rows, f"Czasy kroków rundy w minutach ({_tex_escape(run.name)})",
                f"tab:timings_{run.name}"), encoding="utf-8")

        _plot_dpo(run, cfg, pdir)

        # baseline vs literatura
        lit_f = Path(cfg["paths"]["literature"])
        base = {r["model"]: r for r in rows if r["round"] == 0}
        if base and lit_f.exists():
            lit = yaml.safe_load(lit_f.read_text(encoding="utf-8"))
            brows = []
            for m, r in base.items():
                for task, key in (("gsm8k", "gsm8k/exact_match,flexible-extract"),
                                  ("gsm8k (strict)", "gsm8k/exact_match,strict-match"),
                                  ("mmlu", "mmlu/acc,none")):
                    lt = lit.get(m, {}).get(task.split()[0], {})
                    lv = lt.get("value") if task == task.split()[0] else None
                    brows.append([cfg["models"][m]["name"], task.upper(),
                                  f"{cfg['eval']['num_fewshot'][task.split()[0]]}-shot",
                                  _fmt(key, r.get(key), r.get(stderr_key(key))), "--" if lv is None else f"{lv:.1f}"])
            (tdir / f"baseline_vs_literature_{run.name}.tex").write_text(_tex_table(
                ["Model", "Zbiór", "Ustawienie (nasze)", "Nasz wynik [%]", "Literatura [%]"], brows,
                "Modele wyjściowe: nasz pomiar a wartości z literatury", f"tab:baseline_{run.name}"),
                encoding="utf-8")

    if all_rows:
        keys = sorted({k for r in all_rows for k in r if k not in ("run", "round", "model")})
        with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["run", "round", "model"] + keys)
            w.writeheader()
            w.writerows(all_rows)
    print(f"[report] zapisano do {out}")


if __name__ == "__main__":
    main()
