"""End-to-end plumbing check with a fake model that echoes the gold answer (test-only)."""
from hw4.data import get_split, load_train
from hw4.evaluate import score, summary
from hw4.pipeline import run_strategy


class EchoGold:
    def __init__(self, gold_by_statement):
        self.gold = gold_by_statement

    def generate(self, convs, n=1, temperature=0.0, max_tokens=512, seed=0):
        out = []
        for c in convs:
            st = c[-1]["content"].split("Задача: ")[-1]
            g = self.gold[st]
            code = f"```python\n# demo\nx = Fraction('{g}')\nanswer = x if x.denominator > 1 else int(x)\n```"
            float_code = f"```python\nanswer = float(Fraction('{g}'))\n```"
            cot = f"Міркування.\nВідповідь: {g.replace('.', ',')}"
            r = (code if "Python" in c[0]["content"] else cot)
            out.append([r, float_code if "Python" in c[0]["content"] else cot, "garbage"][:n])
        return out


def test_full_path_reaches_100_percent(tmp_path):
    tr, val = get_split(load_train(), "outputs/split.csv")
    be = EchoGold(dict(zip(val.statement, val.answer)))
    for strat, n in (("pot_fs", 1), ("pot", 3), ("cot_fs", 1), ("cot", 3)):
        res = run_strategy(be, val, strat, n=n)
        s = summary(score(res, val))
        assert s["accuracy"] == 1.0, (strat, s)
