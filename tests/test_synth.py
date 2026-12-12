from collections import Counter
from fractions import Fraction

from hw4.answers import format_value, parse_number
from hw4.synth import GENERATORS, SKILL_TITLES, generate


def test_generators_cover_all_skills_and_answers_are_canonical():
    rows = generate(per_skill=60, seed=3, exclude={"Обчисли: 758 + 467"})
    assert set(Counter(r["skill"] for r in rows).values()) == {60}
    assert set(GENERATORS) == set(SKILL_TITLES)
    for r in rows:
        assert format_value(parse_number(r["answer"]), r["statement"]) == r["answer"], r
        assert Fraction(parse_number(r["answer"])) >= 0
    assert len({r["statement"] for r in rows}) == len(rows)
