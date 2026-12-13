"""Krok 5: DPO [3] + LoRA [1] dla jednego modelu (TRL DPOTrainer [14]).

Referencja = model z początku rundy: przekazujemy peft_config i ref_model=None, więc TRL
liczy log pi_ref jako ten sam model z WYŁĄCZONYM adapterem. Po treningu adapter jest
scalany (merge_and_unload), a scalony model staje się punktem startu i referencją
następnej rundy (rozdz. 3.3).

Wyjście w <out_dir>: model/ (scalony), adapter/ (opcjonalnie), train_log.json, train_summary.json

Samodzielnie (np. na ręcznie przygotowanych parach):
    python -m src.train --config configs/config.yaml --model A \
        --pairs data/sample_pairs.jsonl --out results/train_test/A
"""
from __future__ import annotations

import dataclasses
import inspect
import time
from pathlib import Path

from .common import (base_parser, config_from_args, ensure_dir, free_memory, get_logger,
                     load_tokenizer, read_jsonl, seed_everything, torch_dtype, write_json)


def _dpo_config(tcfg: dict, out_dir: Path, seed: int, logger):
    from trl import DPOConfig
    wanted = dict(
        output_dir=str(out_dir / "checkpoints"),
        beta=tcfg["beta"],
        learning_rate=tcfg["learning_rate"],
        num_train_epochs=tcfg["epochs"],
        per_device_train_batch_size=tcfg["batch_size"],
        gradient_accumulation_steps=tcfg["grad_accum"],
        lr_scheduler_type=tcfg["lr_scheduler"],
        warmup_ratio=tcfg["warmup_ratio"],
        max_length=tcfg["max_length"],
        max_prompt_length=tcfg["max_prompt_length"],
        fp16=tcfg["fp16"],
        gradient_checkpointing=tcfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=tcfg["logging_steps"],
        save_strategy="no",
        report_to="none",
        seed=seed,
        remove_unused_columns=False,
    )
    # różne wersje TRL mają różne pola - przekazujemy tylko istniejące i logujemy resztę
    fields = {f.name for f in dataclasses.fields(DPOConfig)}
    dropped = [k for k in wanted if k not in fields]
    if dropped:
        logger.warning(f"DPOConfig tej wersji TRL nie ma pól: {dropped} (pomijam)")
    return DPOConfig(**{k: v for k, v in wanted.items() if k in fields})


def train_dpo(model_path: str, pairs_path: str | Path, out_dir: str | Path, cfg: dict,
              seed: int, logger) -> dict:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM
    from trl import DPOTrainer

    tcfg = cfg["train"]
    out_dir = ensure_dir(out_dir)
    seed_everything(seed)

    rows = [{k: r[k] for k in ("prompt", "chosen", "rejected")} for r in read_jsonl(pairs_path)]
    ds = Dataset.from_list(rows)
    logger.info(f"DPO: {model_path} na {len(rows)} parach -> {out_dir}")

    tok = load_tokenizer(model_path, padding_side="left")
    use_gpu = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch_dtype(tcfg["torch_dtype"]))
    model.config.use_cache = False
    if tcfg["gradient_checkpointing"]:
        model.enable_input_require_grads()

    lcfg = tcfg["lora"]
    peft_config = LoraConfig(r=lcfg["r"], lora_alpha=lcfg["alpha"], lora_dropout=lcfg["dropout"],
                             target_modules=lcfg["target_modules"], bias="none", task_type="CAUSAL_LM")
    args = _dpo_config(tcfg, out_dir, seed, logger)
    if not use_gpu and getattr(args, "fp16", False):
        args.fp16 = False

    kw = dict(model=model, ref_model=None, args=args, train_dataset=ds, peft_config=peft_config)
    params = inspect.signature(DPOTrainer.__init__).parameters
    kw["processing_class" if "processing_class" in params else "tokenizer"] = tok

    import math
    eff_batch = tcfg["batch_size"] * tcfg["grad_accum"]
    planned_steps = math.ceil(len(rows) / eff_batch) * tcfg["epochs"]
    logger.info(f"Plan: {len(rows)} par, efektywny batch {eff_batch}, {tcfg['epochs']} ep. "
                f"=> ok. {planned_steps} kroków optymalizacji")
    if planned_steps < tcfg["min_optimizer_steps"]:
        logger.warning(f"Tylko {planned_steps} kroków (< min_optimizer_steps={tcfg['min_optimizer_steps']}). "
                       f"Brak zmian po rundzie może wynikać z ustawień, a nie z metody: zwiększcie "
                       f"data.prompts_per_round / generation.k / train.epochs albo zmniejszcie grad_accum.")

    trainer = DPOTrainer(**kw)
    t0 = time.time()
    trainer.train()
    secs = round(time.time() - t0, 1)

    log = trainer.state.log_history
    write_json(out_dir / "train_log.json", log)

    if tcfg["save_adapter"]:
        trainer.model.save_pretrained(out_dir / "adapter")
    merged = trainer.model.merge_and_unload()
    merged = merged.to(torch_dtype(tcfg["save_dtype"]))
    merged.config.use_cache = True
    merged.save_pretrained(out_dir / "model", safe_serialization=True)
    tok.padding_side = "left"
    tok.save_pretrained(out_dir / "model")

    steps = [e for e in log if "loss" in e]
    def _mean(key, part):  # średnia z pierwszej / ostatniej ćwiartki logów (pojedynczy krok jest szumny)
        vals = [e[key] for e in steps if key in e]
        if not vals:
            return None
        q = max(1, len(vals) // 4)
        chunk = vals[:q] if part == "first" else vals[-q:]
        return round(sum(chunk) / len(chunk), 4)

    summary = {
        "base_model": model_path, "n_pairs": len(rows), "train_seconds": secs,
        "optimizer_steps": trainer.state.global_step,
        "first_loss": _mean("loss", "first"), "last_loss": _mean("loss", "last"),
        "first_margin": _mean("rewards/margins", "first"), "last_margin": _mean("rewards/margins", "last"),
        "first_reward_acc": _mean("rewards/accuracies", "first"),
        "last_reward_acc": _mean("rewards/accuracies", "last"),
        "model_dir": str(out_dir / "model"),
    }
    write_json(out_dir / "train_summary.json", summary)
    logger.info(f"DPO gotowe w {secs}s, {summary['optimizer_steps']} kroków: "
                f"loss {summary['first_loss']} -> {summary['last_loss']}, "
                f"margin {summary['first_margin']} -> {summary['last_margin']}, "
                f"reward acc {summary['first_reward_acc']} -> {summary['last_reward_acc']}")
    del trainer, merged, model
    free_memory()
    return summary


def main():
    p = base_parser(__doc__)
    p.add_argument("--model", required=True, help="A lub B (ścieżka z configu)")
    p.add_argument("--model_path", default=None, help="nadpisuje ścieżkę modelu z configu")
    p.add_argument("--pairs", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    cfg = config_from_args(args)
    path = args.model_path or cfg["models"][args.model]["path"]
    train_dpo(path, args.pairs, args.out, cfg, cfg["seed"], get_logger())


if __name__ == "__main__":
    main()
