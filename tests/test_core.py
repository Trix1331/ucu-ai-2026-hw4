from fractions import Fraction

import pytest

from hw4.answers import format_value, parse_cot_answer, parse_number, value_from_program
from hw4.data import get_split, load_train
from hw4.sandbox import extract_code, run_programs


def test_format_rule_reproduces_all_train_answers():
    tr = load_train()
    bad = []
    for st, ans in zip(tr.statement, tr.answer):
        if format_value(parse_number(ans), st) != ans:
            bad.append((st, ans))
    assert not bad, bad[:5]


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Відповідь: 1 220", "1220"),
        ("... отже **Відповідь:** 17,70 кг", "17.7"),
        ("Відповідь: 9/10", "9/10"),
        ("Розв'язання ... 5 + 3 = 8. Відповідь: 8.", "8"),
        ("Відповідь: 0,5", "0.5"),
        ("Отже, 12 яблук", "12"),
        ("Відповідь: $\\frac{3}{4}$", "3/4"),
    ],
)
def test_cot_parsing(text, expected):
    st = "Обчисли: 1,5 + 2,2" if "," in expected or "." in expected else "x"
    assert format_value(parse_cot_answer(text), st) == expected


def test_program_values():
    assert value_from_program("float", repr(26.38 - 23.3)) == Fraction("3.08")
    assert value_from_program("float", repr(2 / 3)) == Fraction(2, 3)
    assert value_from_program("float", repr(1.012 / 1000)) == Fraction("0.001012")
    assert value_from_program("Fraction", "207/10") == Fraction(207, 10)
    assert value_from_program("float", "8.0") == 8
    assert value_from_program("str", "Відповідь: 42") == 42


def test_sandbox():
    codes = [
        "answer = Fraction(207, 10)",
        "print(gcd(128, 144))",
        "while True: pass",
        "answer = 1/0",
        "x = 10**10**8",
        None,
    ]
    res = run_programs(codes)
    assert res[0] == {"ok": True, "type": "Fraction", "value": "207/10"}
    assert res[1]["ok"] and res[1]["value"] == "16"
    assert not any(r["ok"] for r in res[2:])


def test_extract_code():
    r = "Міркування.\n```python\na = 2\nanswer = a * 3\n```\nГотово"
    assert extract_code(r).strip() == "a = 2\nanswer = a * 3"
    assert extract_code("```python\nanswer = 5\n").strip() == "answer = 5"


def test_split_is_stratified_and_stable(tmp_path):
    tr = load_train()
    a_tr, a_val = get_split(tr, tmp_path / "s.csv")
    b_tr, b_val = get_split(tr, tmp_path / "s.csv")
    assert list(a_val.id) == list(b_val.id)
    assert set(a_tr.id).isdisjoint(a_val.id)
    assert a_val.skill.nunique() == tr.skill.nunique()


def test_vllm_prompt_ids_are_ints():
    """Regression: apply_chat_template(tokenize=True) returned a dict in new transformers and the
    keys (strings) were sent to vLLM as token ids."""
    from hw4.llm import VLLMBackend

    class Tok:
        def apply_chat_template(self, conv, add_generation_prompt, tokenize, enable_thinking=False):
            assert tokenize is False
            return "<bos><start_of_turn>user\n" + conv[-1]["content"] + "<end_of_turn>\n<start_of_turn>model\n"

        def encode(self, text, add_special_tokens=True):
            assert add_special_tokens is False  # <bos> is already in the text
            return [2] + [ord(c) % 1000 for c in text[5:]]

    b = VLLMBackend.__new__(VLLMBackend)
    b.tok, b.enable_thinking = Tok(), False
    ids = b._ids([{"role": "user", "content": "2+2"}])
    assert ids and all(isinstance(i, int) for i in ids) and ids[0] == 2
