from hw4.answers import format_value, parse_cot_answer, value_from_program
from hw4.exemplars import EXEMPLARS
from hw4.sandbox import run_programs


def test_exemplar_programs_and_cot_agree_with_answer():
    res = run_programs([e["code"] for e in EXEMPLARS])
    for e, r in zip(EXEMPLARS, res):
        assert r["ok"], (e["statement"], r)
        got = format_value(value_from_program(r["type"], r["value"]), e["statement"])
        assert got == e["answer"], (e["statement"], got)
        assert format_value(parse_cot_answer(e["cot"]), e["statement"]) == e["answer"], e["statement"]


def test_every_skill_has_an_exemplar():
    from hw4.data import load_train
    assert set(load_train().skill) <= {e["skill"] for e in EXEMPLARS}
