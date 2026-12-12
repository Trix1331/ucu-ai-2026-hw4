# HW4 — Ukrainian grade-5 math with Gemma-3-4B / MamayLM-4B

Technical report: [`report.md`](report.md).

Code for the Kaggle competition *Ukrainian School Math with Small LLMs* (UCU AI 2026).
Main idea: **tool use (program-of-thought)** — the model writes a short Python program, we execute it
in a sandbox and only format the value; plus LoRA SFT on teacher programs verified by execution.

## Layout
| path | what |
|---|---|
| `src/hw4/data.py` | loading, fixed stratified 70/30 split (`outputs/split.csv`, seed 2026, 457 val rows) |
| `src/hw4/answers.py` | parse model answers, canonical format (int / `17.7` / `a/b`) |
| `src/hw4/sandbox.py` | run model programs: forked process, CPU/memory/time limits |
| `src/hw4/prompts.py`, `exemplars.py` | 6 prompting strategies; hand-written few-shot exemplars for every skill |
| `src/hw4/llm.py` | vLLM backend (HF transformers fallback, mock for CPU tests) |
| `src/hw4/pipeline.py` | generate → parse/execute → format → self-consistency vote |
| `src/hw4/evaluate.py` | accuracy per skill, error types via `typical_errors` |
| `src/hw4/synth.py` | our own generators of new problems (training data only) |
| `scripts/01…06` | experiments, tables, SFT data, LoRA training, HF upload, test predictions |
| `notebooks/` | Kaggle runners (inference session / Unsloth session) |
| `tests/` | CPU tests (`python -m pytest -q tests`) |

## Run order (Kaggle, T4)
```bash
pip install -r requirements-inference.txt        # vLLM session
python scripts/01_prompting_experiments.py --model mamay --sc 5
python scripts/01_prompting_experiments.py --model gemma --sc 5
python scripts/02_summarize.py                   # -> outputs/tables.md
python scripts/03_make_sft_data.py --teacher qwen3 --per_skill 150 --n 4

pip install -r requirements-train.txt            # separate Unsloth session
python scripts/04_train_lora.py --base mamay --sources train,synthetic --run mamay-pot-syn
python scripts/04_train_lora.py --base mamay --sources train --run mamay-pot-train      # ablation
python scripts/05_push_to_hub.py --run mamay-pot-syn --repo <user>/<name> --merged

# back in the vLLM session
python scripts/01_prompting_experiments.py --model <user>/<name>-merged --tag mamay-pot-syn --strategies pot --sc 8
python scripts/06_predict_test.py --model <user>/<name>-merged --strategy pot --sc 8 --out submissions/final.csv
```
Gemma is gated on Hugging Face: set `HF_TOKEN` for an account that accepted the licence.
T4 has no bfloat16 and current vLLM refuses float16 for Gemma 3, so Gemma/MamayLM run in float32 on both T4s (tp=auto); `01`/`06` stop if a sanity prompt returns empty or garbled
text. Qwen3 (teacher, script 03) runs in float16.

## How the rules are respected
- Test answers come only from Gemma-3-4B / MamayLM-4B or our LoRA fine-tune of them;
  `06_predict_test.py` refuses any other model. Qwen3-4B is used only as a teacher in `03`.
- Code never computes a test answer: it executes the program written by the model, or parses the number it
  wrote, then formats it. Format rule (from train.csv, verified on all 1,526 rows in `tests/`): non-integers
  are decimals if the statement contains a decimal number, otherwise reduced fractions (`207 : 10 → 207/10`).
- Validation rows are never used for prompts, exemplars or training. Exemplars are new problems written
  for this repo. Synthetic problems are produced by our own generators; any that coincide with a validation
  or test statement are dropped.
