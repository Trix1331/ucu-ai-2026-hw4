"""LoRA SFT of Gemma-3-4B / MamayLM-4B on verified program-of-thought solutions (Unsloth, T4-friendly).

  python scripts/04_train_lora.py --base mamay --data outputs/sft/pot_sft.jsonl --sources train,synthetic \
      --run mamay-pot-syn
  python scripts/04_train_lora.py --base mamay --data outputs/sft/pot_sft.jsonl --sources train --run mamay-pot-train

Saves the LoRA adapter to outputs/adapters/<run> and a merged 16-bit model to outputs/merged/<run>
(the merged model is what vLLM loads in scripts 01 and 06). Loss is computed on the model's reply only.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from hw4.llm import resolve  # noqa: E402


def load_rows(path, sources, max_examples, seed):
    import random

    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    rows = [r for r in rows if r["source"] in sources]
    random.Random(seed).shuffle(rows)
    return rows[:max_examples] if max_examples else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="mamay")
    ap.add_argument("--data", default="outputs/sft/pot_sft.jsonl")
    ap.add_argument("--sources", default="train,synthetic")
    ap.add_argument("--run", required=True)
    ap.add_argument("--max_examples", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_acc", type=int, default=2)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--load_in_4bit", type=int, default=1)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--no_merge", action="store_true")
    a = ap.parse_args()

    rows = load_rows(a.data, set(a.sources.split(",")), a.max_examples, a.seed)
    print(f"{len(rows)} training examples from {a.sources}")

    from unsloth import FastModel  # import before transformers/trl (Unsloth patches them)
    from unsloth.chat_templates import get_chat_template, train_on_responses_only
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    model, tok = FastModel.from_pretrained(model_name=resolve(a.base), max_seq_length=a.max_len,
                                           load_in_4bit=bool(a.load_in_4bit), full_finetuning=False)
    model = FastModel.get_peft_model(model, finetune_vision_layers=False, finetune_language_layers=True,
                                     finetune_attention_modules=True, finetune_mlp_modules=True,
                                     r=a.r, lora_alpha=a.alpha, lora_dropout=0, bias="none", random_state=a.seed)
    tok = get_chat_template(tok, chat_template="gemma-3")

    def to_text(ex):
        # the trainer adds <bos> itself, so drop the one written by the chat template
        return {"text": tok.apply_chat_template(ex["messages"], tokenize=False).removeprefix("<bos>")}

    ds = Dataset.from_list([{"messages": r["messages"]} for r in rows]).map(to_text, remove_columns=["messages"])
    print(ds[0]["text"][-300:])

    out = Path("outputs/adapters") / a.run
    cfg_kw = dict(dataset_text_field="text", per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.grad_acc,
                  num_train_epochs=a.epochs, learning_rate=a.lr, warmup_ratio=0.05, lr_scheduler_type="cosine",
                  optim="adamw_8bit", weight_decay=0.01, logging_steps=20, save_strategy="no", seed=a.seed,
                  report_to="none", output_dir=str(out / "ckpt"))
    try:  # TRL renamed max_seq_length -> max_length
        cfg = SFTConfig(**cfg_kw, max_length=a.max_len)
    except TypeError:
        cfg = SFTConfig(**cfg_kw, max_seq_length=a.max_len)
    try:
        trainer = SFTTrainer(model=model, processing_class=tok, train_dataset=ds, args=cfg)
    except TypeError:  # older TRL
        trainer = SFTTrainer(model=model, tokenizer=tok, train_dataset=ds, args=cfg)
    trainer = train_on_responses_only(trainer, instruction_part="<start_of_turn>user\n",
                                      response_part="<start_of_turn>model\n")
    stats = trainer.train()

    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    meta = {"base_model": resolve(a.base), "data": a.data, "sources": a.sources, "n_examples": len(rows),
            "epochs": a.epochs, "lr": a.lr, "lora_r": a.r, "lora_alpha": a.alpha, "batch_size": a.bs,
            "grad_acc": a.grad_acc, "max_len": a.max_len, "load_in_4bit": bool(a.load_in_4bit),
            "train_loss": round(stats.training_loss, 4), "runtime_min": round(stats.metrics["train_runtime"] / 60, 1)}
    (out / "train_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta)
    if not a.no_merge:
        merged = Path("outputs/merged") / a.run
        model.save_pretrained_merged(str(merged), tok)
        print("merged model ->", merged)


if __name__ == "__main__":
    main()
