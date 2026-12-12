"""Execute model-written Python programs (tool use) safely and in parallel.

Each program runs in a forked child process with CPU, memory and wall-clock limits.
The namespace provides only standard-library tools (math, Fraction, Decimal);
the program must put its result in a variable `answer` (or print it last).

Run as a separate process (`python -m hw4.sandbox in.jsonl out.jsonl`) when the
parent holds a CUDA context; `run_programs()` does that automatically.
"""
from __future__ import annotations

import contextlib
import io
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PRELUDE = (
    "import math\n"
    "from math import gcd, lcm, sqrt, isqrt, floor, ceil\n"
    "from fractions import Fraction\n"
    "from decimal import Decimal\n"
)
_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL)
_BANNED = re.compile(r"\b(?:subprocess|socket|shutil|os\.system|os\.remove|open\(|__import__|input\()")


def extract_code(response: str) -> str | None:
    """Last ```python block of the response (or an unterminated one)."""
    if not response:
        return None
    blocks = _BLOCK_RE.findall(response)
    if blocks:
        return blocks[-1]
    if "```" in response:  # generation cut before the closing fence
        tail = response.split("```")[-1]
        return re.sub(r"^(?:python|py)\s*\n", "", tail)
    if "answer" in response and "=" in response:
        return response
    return None


def _child(code: str, conn) -> None:
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    except Exception:
        pass
    out = io.StringIO()
    ns: dict = {"__name__": "__main__"}
    try:
        with contextlib.redirect_stdout(out):
            exec(PRELUDE, ns)
            exec(code, ns)
        if "answer" in ns:
            val = ns["answer"]
        else:
            lines = [ln for ln in out.getvalue().strip().splitlines() if ln.strip()]
            val = lines[-1] if lines else None
        if val is None:
            conn.send({"ok": False, "error": "no answer"})
        else:
            conn.send({"ok": True, "type": type(val).__name__, "value": str(val)[:200]})
    except BaseException as e:  # noqa: BLE001 - report any failure of model code
        conn.send({"ok": False, "error": f"{type(e).__name__}: {str(e)[:150]}"})
    finally:
        conn.close()


def run_one(code: str | None, timeout: float = 5.0) -> dict:
    if not code or not code.strip():
        return {"ok": False, "error": "no code"}
    if _BANNED.search(code):
        return {"ok": False, "error": "banned call"}
    ctx = mp.get_context("fork")
    recv, send = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_child, args=(code, send), daemon=True)
    p.start()
    send.close()
    try:
        res = recv.recv() if recv.poll(timeout) else {"ok": False, "error": "timeout"}
    except EOFError:
        res = {"ok": False, "error": "killed (cpu/memory limit)"}
    finally:
        if p.is_alive():
            p.kill()
        p.join()
        recv.close()
    return res


def run_programs_local(codes: list[str | None], workers: int | None = None) -> list[dict]:
    workers = workers or max(1, os.cpu_count() or 1)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(run_one, codes))


def run_programs(codes: list[str | None], isolated: bool = True) -> list[dict]:
    """Execute many programs. isolated=True runs them from a fresh CUDA-free process."""
    if not isolated:
        return run_programs_local(codes)
    with tempfile.TemporaryDirectory() as d:
        inp, out = Path(d, "in.jsonl"), Path(d, "out.jsonl")
        inp.write_text("\n".join(json.dumps({"code": c}) for c in codes), encoding="utf-8")
        src = str(Path(__file__).resolve().parents[1])
        env = {**os.environ, "PYTHONPATH": src + os.pathsep + os.environ.get("PYTHONPATH", "")}
        subprocess.run([sys.executable, "-m", "hw4.sandbox", str(inp), str(out)], check=True, env=env)
        return [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]


if __name__ == "__main__":
    src_path, dst_path = sys.argv[1], sys.argv[2]
    lines = Path(src_path).read_text(encoding="utf-8").splitlines()
    codes = [json.loads(l)["code"] for l in lines] if lines else []
    results = run_programs_local(codes)
    Path(dst_path).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in results), encoding="utf-8")
