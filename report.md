---
title: Homework 4 — Grade-5 math with MamayLM
author: Mykhailo Brytan
course: Artificial Intelligence · UCU
date: 2026-12-12
---

## Introduction

The task is to answer Ukrainian grade-5 math problems with a model no larger than Gemma-3-4B. The host code must not solve a test problem on its own. It may execute a program the model wrote, or read a number the model wrote, and then format that value. The allowed models are `google/gemma-3-4b-it` and `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`. `Qwen/Qwen3-4B` is wired up only as a teacher in the fine-tuning script. `scripts/06_predict_test.py` refuses it for test predictions.

## Method

Comparisons share one split of `train.csv`: 30% validation, stratified by skill, seed 2026, 457 validation rows, stored in `outputs/split.csv`. Validation statements are left out of prompts, few-shot examples, and any training set.

Six prompts are implemented: answer-only (`direct`), written solutions (`cot`, `plan_solve`), the same with three same-skill examples (`cot_fs`), and a short Python program that stores the result in `answer` (`pot`, `pot_fs`, with `Fraction` for division). The examples are new problems written for this repository. `tests/test_exemplars.py` runs every program and parses every written solution.

Each program runs in a forked process with CPU, memory, and wall-clock limits. The process is given `math`, `Fraction`, and `Decimal`, and it cannot open files or spawn a subprocess. If the program returns a value, the host formats it. Integers stay integers. A non-integer becomes a decimal when the statement already contains a decimal number, and a reduced fraction otherwise. `tests/test_core.py` checks that this reproduces every gold answer in `train.csv` (1,526 rows).

When several samples are drawn, the answer is a majority vote over values that parsed. A tie keeps the earliest sample. On the test set, a row with no value, or with agreement below 0.6, can be sent to a second prompt. The samples are pooled, and the first strategy wins a tie.

A LoRA path is in the repository too. A teacher writes programs for the training split and for synthetic problems from `src/hw4/synth.py`; a program is kept only when execution matches the known answer, and `scripts/04_train_lora.py` can train a rank-16 adapter on those replies. I did not run it for the submission below.

## Experiments

The Kaggle session used two T4 GPUs and vLLM 0.35.0. The stock configuration does not start. This vLLM build refuses float16 for Gemma 3, and a T4 has no bfloat16, so the weights have to be float32. The Triton attention kernel then selects a tile of 32 for Gemma 3. That tile needs 80 KiB of shared memory, and a T4 has 64 KiB, so the launch fails with an out-of-resource error. A tile of 16 needs 48 KiB. `patch_vllm_for_t4_fp32` writes that change into vLLM before the worker processes import it. After the patch, MamayLM loaded in float32 with tensor parallel size 2 and `max_model_len` 2048. vLLM warned that Turing tensor cores do not support float32 matmul and set IEEE precision for the chunked-prefill kernels. Generation still finished.

In that session `python -m pytest -q tests` reported 17 passed. I did not run `scripts/01_prompting_experiments.py`, so there is no validation accuracy for the six prompts. I also did not run the teacher-data or LoRA scripts, so there is no fine-tuned checkpoint and nothing was uploaded to Hugging Face.

The test prediction that did finish is saved, with outputs, in `notebooks/kaggle_inference.ipynb`:

```bash
python scripts/06_predict_test.py --model mamay --strategy pot_fs --sc 1 \
  --fallback cot_fs --fallback_n 1 --chunk 400
```

With a single greedy sample, agreement is 1 when the program returns a number and 0 when it does not. The fallback therefore fired on failed programs: 31 of 3,561 test rows. Each of those rows received one greedy `cot_fs` sample, pooled with the program attempt. The script then had an answer on every row. Mean agreement was 0.996. One answer is the number 0. The file has the same ids, in the same order, as `sample_submission.csv`.

## Final model

The submission uses the base checkpoint `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`, with no adapter. The prompt is few-shot program-of-thought (three same-skill examples). The sandbox executes the program. Rows the program leaves blank get one chain-of-thought sample from the same model.

## Conclusion

Once the Triton tile fits in the T4's 64 KiB of shared memory, base MamayLM in float32 produces a complete test file through program-of-thought, with a chain-of-thought sample on the 31 rows whose program did not return a number. The prompt comparison and the LoRA training were not run, so this submission has no validation table and no Hugging Face model.

## Appendix

| Setting | Value |
|---|---|
| Model | `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0` |
| Devices | float32, 2× T4, tensor parallel 2 |
| vLLM | 0.35.0, Triton attention tile 16 |
| Prompt | `pot_fs`, 1 greedy sample, 3 exemplars |
| Fallback | `cot_fs`, 1 greedy sample, if the program returns nothing |
| Test rows | 3,561 |
| Rows sent to fallback | 31 |
| Mean agreement | 0.996 |
| Answers equal to 0 | 1 |
| CPU tests | 17 passed |
