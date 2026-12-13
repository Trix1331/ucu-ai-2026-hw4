---
title: Homework 4 — Grade-5 math with MamayLM
author: Mykhailo Brytan
course: Artificial Intelligence · UCU
date: 2026-12-12
---

## Introduction

The task is Ukrainian grade-5 math, answered by a model no larger than Gemma-3-4B. The code around the model only runs a program the model wrote, or reads a number out of the model's text, and then formats that value. Submissions have to come from `google/gemma-3-4b-it` or `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`. `scripts/06_predict_test.py` rejects any other model, including `Qwen/Qwen3-4B`.

## Method

`outputs/split.csv` holds one split of `train.csv`: 30% validation, stratified by skill, seed 2026, 457 rows. Those statements stay out of the prompts and out of the few-shot examples.

Six prompts are in the code. `direct` asks for the answer line and nothing else. `cot` and `plan_solve` ask for a written solution. `cot_fs` adds three worked examples of the same skill. `pot` and `pot_fs` ask for a short Python program that leaves the result in `answer`, using `Fraction` for division. The examples are new problems written for this repository. `tests/test_exemplars.py` runs every program and checks that the written solution gives the same number.

Each program runs in a forked process, with limits on CPU, memory, and wall time. The process gets `math`, `Fraction`, and `Decimal`. It cannot open files or start another process. If it returns a value, the host formats it. Integers stay integers. A non-integer is written as a decimal when the problem already contains a decimal number, and as a reduced fraction otherwise. `tests/test_core.py` checks this against all 1,526 gold answers in `train.csv`.

Several samples, when they are drawn, are reduced to a majority vote over the values that parsed. A tie keeps the earliest sample. On the test set a row with no value, or with agreement below 0.6, can be sent through a second prompt. Those samples are pooled with the first ones, and the first strategy wins a tie.

## Experiments

The Kaggle session used two T4 GPUs and vLLM 0.35.0. This build of vLLM will not load Gemma 3 in float16, and a T4 has no bfloat16, so the weights went in as float32. The Triton attention kernel then picked a tile of 32 for Gemma 3. That tile wants 80 KiB of shared memory. A T4 has 64 KiB, and the launch dies with an out-of-resource error. A tile of 16 fits in 48 KiB. `patch_vllm_for_t4_fp32` writes the change into vLLM before the worker processes import it. After that, MamayLM loaded in float32 with tensor parallel size 2 and `max_model_len` 2048. vLLM printed a warning that Turing tensor cores do not do float32 matmul, and it switched the chunked-prefill kernels to IEEE precision. Generation ran through to the end.

In the same session `python -m pytest -q tests` reported 17 passed.

The test file was produced by the command below. The notebook with the outputs is `notebooks/kaggle_inference.ipynb`.

```bash
python scripts/06_predict_test.py --model mamay --strategy pot_fs --sc 1 \
  --fallback cot_fs --fallback_n 1 --chunk 400
```

With one greedy sample, agreement is 1 when the program returns a number and 0 when it does not, so the fallback only sees failed programs. That was 31 of 3,561 test rows. Each of those rows got one greedy `cot_fs` sample, pooled with the program attempt. Every row then had an answer. Mean agreement was 0.996, and one of the answers is the number 0. The file has the same ids, in the same order, as `sample_submission.csv`.

## Final model

The submission is the base checkpoint `INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0`. The prompt is few-shot program-of-thought: three examples of the same skill, then the test problem. The sandbox runs the program. A row whose program returns nothing gets one chain-of-thought sample from the same model.

## Conclusion

The file I am submitting is greedy few-shot program-of-thought from the base MamayLM checkpoint. Where the program returned nothing, that row has one chain-of-thought sample from the same model.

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
