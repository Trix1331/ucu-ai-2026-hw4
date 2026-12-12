"""Generation backends: vLLM (main), Hugging Face transformers (fallback), mock (CPU tests)."""
from __future__ import annotations

import gc
import os
from typing import Protocol

MODELS = {
    "gemma": "google/gemma-3-4b-it",
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "qwen3": "Qwen/Qwen3-4B",  # teacher only - never used for test predictions
}
ALLOWED_FOR_SUBMISSION = ("gemma", "mamay", "gemma-3-4b", "mamaylm")


def resolve(model: str) -> str:
    return MODELS.get(model, model)


class Backend(Protocol):
    def generate(self, convs: list[list[dict]], n: int = 1, temperature: float = 0.0,
                 max_tokens: int = 512, seed: int = 0) -> list[list[str]]: ...


_T4_MARK = "hw4 T4 fp32 patch"
_T4_OLD = '    """Select tile size with Gemma3-specific optimization."""\n'
_T4_NEW = _T4_OLD + "    if element_size >= 4 and head_size >= 256:  # hw4 T4 fp32 patch: 64 KiB shared memory limit\n        return 16\n"


def patch_vllm_for_t4_fp32() -> bool:
    """vLLM 0.35 runs Gemma 3 only in bf16/fp32. On a T4 (no bf16) fp32 is needed, but the Triton
    attention kernel with a tile size of 32 (sliding-window AND global layers) needs 80 KiB shared memory while a T4 has 64 KiB
    ('out of resource: shared memory'). Tile 16 needs 48 KiB. Must run before vllm is imported
    (workers read the patched file from disk). Returns True if the file was patched or already is."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return False
    f = Path(spec.submodule_search_locations[0]) / "v1/attention/ops/triton_unified_attention.py"
    if not f.exists():
        return False
    txt = f.read_text()
    if _T4_MARK in txt:
        return True
    if _T4_OLD not in txt:
        print("WARNING: vLLM tile-size code not found; T4 fp32 patch not applied (other vLLM version?)")
        return False
    f.write_text(txt.replace(_T4_OLD, _T4_NEW))
    print("patched vLLM Triton attention tile size 32 -> 16 (all Gemma-3 layers) for T4 float32")
    return True


class VLLMBackend:
    """vLLM offline engine. A T4 has no bfloat16 and current vLLM refuses float16 for Gemma 3
    (numerical instability), so Gemma/MamayLM run in float32, sharded over both GPUs (tp=0 -> all
    visible GPUs). Qwen3 (teacher) is fine in float16 on a single GPU."""

    def __init__(self, model: str, dtype: str = "float32", max_model_len: int = 2048,
                 tp: int = 0, gpu_mem: float = 0.95, enable_thinking: bool = False,
                 max_num_seqs: int = 32, max_num_batched_tokens: int = 2048, enforce_eager: bool = False):
        if dtype == "float32":
            patch_vllm_for_t4_fp32()
        from vllm import LLM

        if tp <= 0:
            import torch

            tp = max(1, torch.cuda.device_count())
        # float32 weights take 8.4 GiB per T4: little is left for the KV cache, so keep the activation
        # buffers small (short prompts: <= ~700 tokens + 512 generated).
        kw = dict(model=resolve(model), dtype=dtype, max_model_len=max_model_len, tensor_parallel_size=tp,
                  gpu_memory_utilization=gpu_mem, seed=0, trust_remote_code=False, max_num_seqs=max_num_seqs,
                  max_num_batched_tokens=max_num_batched_tokens, enforce_eager=enforce_eager)
        try:  # Gemma-3 4B is a vision-language model: disable the image tower inputs
            self.llm = LLM(**kw, limit_mm_per_prompt={"image": 0})
        except (TypeError, ValueError):
            self.llm = LLM(**kw)
        self.tok = self.llm.get_tokenizer()
        self.enable_thinking = enable_thinking

    def _ids(self, conv):
        """Token ids of the chat prompt. Render the template to text and encode it ourselves:
        newer transformers return a BatchEncoding (dict) from apply_chat_template(tokenize=True),
        and the template already starts with <bos>, so no special tokens are added again."""
        text = self.tok.apply_chat_template(conv, add_generation_prompt=True, tokenize=False,
                                            enable_thinking=self.enable_thinking)
        ids = self.tok.encode(text, add_special_tokens=False)
        if hasattr(ids, "keys"):  # BatchEncoding / dict
            ids = ids["input_ids"]
        ids = [int(i) for i in ids]
        return ids

    def generate(self, convs, n=1, temperature=0.0, max_tokens=512, seed=0):
        from vllm import SamplingParams

        sp = SamplingParams(n=n, temperature=temperature, top_p=0.95 if temperature > 0 else 1.0,
                            max_tokens=max_tokens, seed=seed, stop=["<end_of_turn>", "<|im_end|>"])
        prompts = [{"prompt_token_ids": list(self._ids(c))} for c in convs]
        outs = self.llm.generate(prompts, sp, use_tqdm=True)
        return [[o.text for o in out.outputs] for out in outs]

    def close(self):
        del self.llm
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


class HFBackend:
    """Plain transformers backend (slower than vLLM, but works on a T4 in float32). Batched, left padding,
    prompts sorted by length; the model is sharded over all visible GPUs (device_map=auto)."""

    def __init__(self, model: str, dtype: str = "float32", batch_size: int = 8, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        name = resolve(model)
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        td = getattr(torch, dtype)
        # leave room on every GPU for activations/KV cache (GPU 0 also holds the embeddings)
        ng = torch.cuda.device_count()
        mm = {i: "9GiB" if i == 0 else "11GiB" for i in range(ng)} if ng > 1 else None
        kw = dict(torch_dtype=td, device_map="auto", **({"max_memory": mm} if mm else {}))
        try:
            self.model = AutoModelForCausalLM.from_pretrained(name, **kw)
        except ValueError:
            from transformers import Gemma3ForConditionalGeneration

            self.model = Gemma3ForConditionalGeneration.from_pretrained(name, **kw)
        self.model.eval()
        self.bs = batch_size

    def generate(self, convs, n=1, temperature=0.0, max_tokens=512, seed=0):
        if temperature == 0 and n > 1:  # greedy samples are identical
            return [r * n for r in self.generate(convs, 1, 0.0, max_tokens, seed)]
        torch = self.torch
        torch.manual_seed(seed)
        texts = [self.tok.apply_chat_template(c, add_generation_prompt=True, tokenize=False) for c in convs]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # similar lengths -> less padding
        bs = max(1, self.bs // n)
        res: list = [None] * len(texts)
        for b, k in enumerate(range(0, len(order), bs)):
            idx = order[k:k + bs]
            for i, g in self._run(idx, texts, n, temperature, max_tokens):
                res[i] = g
            if b % 10 == 0:
                print(f"  hf generate: {min(k + bs, len(order))}/{len(order)}", flush=True)
        return res

    def _run(self, idx, texts, n, temperature, max_tokens):
        """Generate for the prompts `idx`; on CUDA OOM split the batch in halves and retry."""
        torch = self.torch
        try:
            enc = self.tok([texts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False)
            enc = enc.to(self.model.device)
            with torch.no_grad():
                out = self.model.generate(**enc, max_new_tokens=max_tokens, do_sample=temperature > 0,
                                          temperature=temperature if temperature > 0 else None,
                                          top_p=0.95 if temperature > 0 else None, top_k=None,
                                          num_return_sequences=n)
            gen = self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            return [(i, gen[j * n:(j + 1) * n]) for j, i in enumerate(idx)]
        except torch.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            if len(idx) == 1:
                raise
            h = len(idx) // 2
            print(f"  CUDA OOM at batch {len(idx)}: splitting", flush=True)
            return (self._run(idx[:h], texts, n, temperature, max_tokens)
                    + self._run(idx[h:], texts, n, temperature, max_tokens))

    def close(self):
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


class MockBackend:
    """CPU stand-in used by the dry run and tests: returns a fixed answer in the requested style."""

    def __init__(self, *_, **__):
        pass

    def generate(self, convs, n=1, temperature=0.0, max_tokens=512, seed=0):
        out = []
        for c in convs:
            is_code = "Python" in c[0]["content"]
            r = "```python\n# mock\nanswer = Fraction(84, 2)\n```" if is_code else "Міркування...\nВідповідь: 42"
            out.append([r] * n)
        return out

    def close(self):
        pass


def _free_gpu() -> None:
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def make_backend(model: str, backend: str = "vllm", **kw) -> Backend:
    if backend == "mock" or os.environ.get("HW4_MOCK") == "1":
        return MockBackend()
    if backend == "hf":
        return HFBackend(model, **kw)
    # vLLM with float32 on a T4 is tight on memory: try a few configurations, then fall back to transformers
    ladder = [dict(),                                                        # CUDA graphs, small buffers
              dict(enforce_eager=True, max_num_seqs=16, max_num_batched_tokens=1024)]  # no CUDA graphs
    for i, extra in enumerate(ladder, 1):
        be = None
        try:
            print(f"starting vLLM (attempt {i}/{len(ladder)}) {extra or ''}", flush=True)
            be = VLLMBackend(model, **{**kw, **extra})
            be.generate([[{"role": "user", "content": "2+2="}]], max_tokens=4)  # smoke test: can it generate?
            return be
        except Exception as e:
            if be is not None:
                try:
                    be.close()
                except Exception:
                    pass
            print(f"WARNING: vLLM attempt {i} failed ({type(e).__name__}: {str(e)[:300]})", flush=True)
            _free_gpu()
    print("Falling back to the transformers backend (float32, much slower).", flush=True)
    return HFBackend(model, **{k: v for k, v in kw.items() if k in ("dtype", "batch_size")})


def check_not_garbled(backend: Backend) -> None:
    """Fail fast if fp16 overflow produced empty or garbled text."""
    conv = [{"role": "user", "content": "Скільки буде 2 + 3? Відповідай одним числом."}]
    out = backend.generate([conv], max_tokens=16)[0][0]
    print("sanity check output:", repr(out[:80]))
    if not out.strip() or "5" not in out:
        raise RuntimeError("Model output looks empty/garbled (fp16 overflow?). Use --dtype float32.")
