"""Publish a LoRA adapter (and optionally the merged model) to the Hugging Face Hub with a model card.

  export HF_TOKEN=...   (Kaggle: Add-ons -> Secrets)
  python scripts/05_push_to_hub.py --run mamay-pot-syn --repo <hf-user>/mamaylm-4b-ukr-math-pot-lora \
      --val_tag mamay-pot-syn --val_strategy pot_sc8 [--merged]

The card is filled from train_config.json, the SFT data yield file and outputs/experiments/summary.csv.
Review MODEL_CARD.md before pushing - the "Notes" section is for your own words.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

CARD = """---
base_model: {base}
library_name: peft
language: [uk]
license: gemma
tags: [math, ukrainian, lora, unsloth, program-of-thought]
---
# {name}

LoRA adapter for **{base}** that solves Ukrainian grade-5 math word problems by writing a short
Python program (program-of-thought). The program is executed and its `answer` variable is the result.
Made for HW4 of UCU AI 2026 (Kaggle: *Ukrainian School Math with Small LLMs*).

## Training data
- {n_examples} chat examples, sources: `{sources}`.
- `train`: problems from the training part of a fixed 70/30 split of the competition's `train.csv`
  (the 30 % validation part was never used for training).
- `synthetic`: new problems from our own generators (code in the repository, `src/hw4/synth.py`),
  29 skills, answers computed exactly; problems identical to a validation or test statement were removed.
- Solutions: written by the teacher model `{teacher}` as Python programs with few-shot prompting;
  each program was executed and **kept only if its answer matched the known answer** (rejection sampling).

## Training setup
Unsloth + TRL SFT, loss on the model reply only. LoRA r={lora_r}, alpha={lora_alpha}, all linear layers of the
language model, lr={lr}, epochs={epochs}, batch {batch_size}x{grad_acc}, max length {max_len},
4-bit base: {load_in_4bit}. Final train loss {train_loss}; {runtime_min} min on one T4.

## Validation accuracy (457 held-out problems from train.csv)
{val_table}

## Usage
Prompt (user turn) = the `pot` instruction from `src/hw4/prompts.py` + `Тема: <skill_title>\\nЗадача: <statement>`.
Run the returned code with `math`, `Fraction`, `gcd`, `lcm`, `isqrt` available and read `answer`.

## Notes
<!-- your own description, limitations -->
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--teacher", default="Qwen/Qwen3-4B (non-thinking mode)")
    ap.add_argument("--val_tag", default=None)
    ap.add_argument("--val_strategy", default=None)
    ap.add_argument("--merged", action="store_true", help="also push merged 16-bit weights to <repo>-merged")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()

    ad = Path("outputs/adapters") / a.run
    meta = json.loads((ad / "train_config.json").read_text(encoding="utf-8"))
    val_table = "(run scripts/01 on the merged model first)"
    summ = Path("outputs/experiments/summary.csv")
    if summ.exists():
        s = pd.read_csv(summ)
        tags = [t for t in (a.val_tag or a.run, meta["base_model"].split("/")[-1], "mamay", "gemma")]
        s = s[s.model.isin(tags)]
        if a.val_strategy:
            s = s[(s.model != (a.val_tag or a.run)) | (s.strategy == a.val_strategy)]
        if len(s):
            val_table = s.drop_duplicates(["model", "strategy"], keep="last")[["model", "strategy", "accuracy"]] \
                .sort_values("accuracy", ascending=False).head(12).to_markdown(index=False, floatfmt=".3f")
    card = CARD.format(name=a.repo.split("/")[-1], base=meta["base_model"], teacher=a.teacher,
                       val_table=val_table, **{k: v for k, v in meta.items() if k != "base_model"})
    (ad / "README.md").write_text(card, encoding="utf-8")
    print(card)
    if a.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, exist_ok=True)
    api.upload_folder(folder_path=str(ad), repo_id=a.repo, ignore_patterns=["ckpt/*"])
    print("pushed adapter ->", f"https://huggingface.co/{a.repo}")
    if a.merged:
        mrepo = a.repo + "-merged"
        api.create_repo(mrepo, exist_ok=True)
        api.upload_folder(folder_path=f"outputs/merged/{a.run}", repo_id=mrepo)
        api.upload_file(path_or_fileobj=str(ad / "README.md"), path_in_repo="README.md", repo_id=mrepo)
        print("pushed merged ->", f"https://huggingface.co/{mrepo}")


if __name__ == "__main__":
    main()
