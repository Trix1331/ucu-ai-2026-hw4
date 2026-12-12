"""Prompting strategies. Each strategy turns a problem row into a chat conversation.

Strategy   | kind | description
-----------|------|-------------------------------------------------------------
direct     | text | zero-shot, answer only
cot        | text | zero-shot chain of thought (like the organisers' baseline)
plan_solve | text | zero-shot plan-and-solve
cot_fs     | text | few-shot CoT, exemplars of the same skill (exemplars.py)
pot        | code | zero-shot program-of-thought: model writes Python, we execute it
pot_fs     | code | few-shot program-of-thought with same-skill exemplars
The fine-tuned model is prompted with `pot` (same prompt as the base model for a fair comparison).
"""
from __future__ import annotations

from .exemplars import exemplars_for

_ANS = "В останньому рядку напиши: Відповідь: <число>"
_FMT = ("Відповідь - одне число без одиниць вимірювання. Десятковий дріб пиши з крапкою (17.7), "
        "звичайний дріб - у вигляді a/b.")

INSTRUCTIONS = {
    "direct": "Розв'яжи задачу з математики для 5 класу. Не пиши пояснень, напиши лише один рядок: Відповідь: <число>. " + _FMT,
    "cot": ("Розв'яжи задачу з математики для 5 класу. Міркуй крок за кроком і дуже уважно виконуй обчислення: "
            "багатоцифрові числа додавай, віднімай, множ і діли стовпчиком, перевіряй результат оберненою дією. "
            + _ANS + ". " + _FMT),
    "plan_solve": ("Розв'яжи задачу з математики для 5 класу. Спочатку коротко поясни, що відомо і що треба знайти, "
                   "і склади план розв'язання. Потім виконай план крок за кроком, уважно обчислюючи кожен "
                   "проміжний результат і перевіряючи його. " + _ANS + ". " + _FMT),
    "pot": ("Розв'яжи задачу з математики для 5 класу, написавши коротку програму мовою Python. "
            "Програма має обчислити відповідь і записати її у змінну answer. "
            "Для ділення використовуй Fraction(a, b), десяткові дроби записуй як Fraction('2.5'). "
            "Уже імпортовано: math, Fraction, gcd, lcm, isqrt. "
            "Коротко поясни кроки коментарями в коді. Поверни лише код у блоці ```python ... ```."),
}
INSTRUCTIONS["cot_fs"] = INSTRUCTIONS["cot"]
INSTRUCTIONS["pot_fs"] = INSTRUCTIONS["pot"]

KIND = {"direct": "text", "cot": "text", "plan_solve": "text", "cot_fs": "text", "pot": "code", "pot_fs": "code"}
MAX_TOKENS = {"direct": 32, "cot": 768, "plan_solve": 900, "cot_fs": 768, "pot": 400, "pot_fs": 400}
STRATEGIES = list(KIND)


def problem_text(row) -> str:
    title = row.get("skill_title", "") if hasattr(row, "get") else ""
    head = f"Тема: {title}\n" if title else ""
    return f"{head}Задача: {row['statement']}"


def _reply(ex: dict, kind: str) -> str:
    return f"```python\n{ex['code']}\n```" if kind == "code" else ex["cot"]


def build_conversation(row, strategy: str, k_shot: int = 3) -> list[dict]:
    """Chat messages (user/assistant). The instruction goes into the first user turn,
    which is what the Gemma-3 chat template does with a system prompt anyway."""
    instr, kind = INSTRUCTIONS[strategy], KIND[strategy]
    msgs: list[dict] = []
    shots = exemplars_for(row["skill"], k_shot) if strategy.endswith("_fs") else []
    for ex in shots:
        same = ex["skill"] == row["skill"]
        ex_row = {"statement": ex["statement"], "skill_title": row.get("skill_title", "") if same else ""}
        msgs.append({"role": "user", "content": problem_text(ex_row)})
        msgs.append({"role": "assistant", "content": _reply(ex, kind)})
    msgs.append({"role": "user", "content": problem_text(row)})
    msgs[0] = {"role": "user", "content": instr + "\n\n" + msgs[0]["content"]}
    return msgs
