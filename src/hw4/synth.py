"""Our own generators of new grade-5 problems with verified answers (synthetic TRAINING data only).

Written from scratch for this homework (not the dataset's task generators). The answers
are computed here exactly (Fraction) and are used only as labels to verify teacher
solutions before fine-tuning. These functions are never used to answer test problems.
"""
from __future__ import annotations

import random
from fractions import Fraction
from math import gcd, lcm

from .answers import format_value

SKILL_TITLES = {
    "AVG": "Середнє арифметичне", "D-ADD": "Додавання десяткових дробів",
    "D-MUL10": "Множення й ділення десяткових на 10, 100, 1000", "D-SUB": "Віднімання десяткових дробів",
    "EQ-ADD-SUB": "Рівняння: додавання й віднімання", "EQ-MUL": "Рівняння: множення й ділення",
    "F-MIXED": "Неправильний дріб і мішане число", "F-REDUCE": "Скорочення дробів",
    "G-AREA": "Площа прямокутника й квадрата", "G-PERIM": "Периметр прямокутника й квадрата",
    "G-VOL": "Об'єм прямокутного паралелепіпеда", "MOTION": "Задачі на рух",
    "N-ADD-MULTI": "Додавання багатоцифрових чисел стовпчиком", "N-DIV-MULTI": "Ділення багатоцифрового числа на число",
    "N-DIVREM": "Ділення з остачею", "N-DIVTEST": "Ознаки подільності", "N-GCD": "Найбільший спільний дільник",
    "N-LCM": "Найменше спільне кратне", "N-MUL-MULTI": "Множення багатоцифрового числа на одноцифрове й двоцифрове",
    "N-ORDER": "Порядок дій у виразах з додаванням і множенням", "N-POWER": "Степінь числа",
    "N-ROUND": "Округлення натуральних чисел", "N-SUB-MULTI": "Віднімання багатоцифрових чисел стовпчиком",
    "P-PCT": "Відсотки", "U-LEN": "Одиниці довжини: від міліметра до кілометра",
    "U-MASS": "Одиниці маси: грам, кілограм, центнер, тонна", "U-TIME": "Одиниці часу: секунда, хвилина, година, доба",
    "WORD-1": "Текстові задачі в одну дію", "WORD-2": "Текстові задачі у дві дії",
}


def plural(n: int, one: str, few: str, many: str) -> str:
    """Ukrainian noun form after a number: 1 зошит, 2 зошити, 5 зошитів."""
    if n % 10 == 1 and n % 100 != 11:
        return one
    if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14:
        return few
    return many


def dec(x: Fraction) -> str:
    """Decimal written with a comma, as in the statements."""
    return format_value(x, "1,5").replace(".", ",") if x.denominator != 1 else str(x.numerator)


def rand_dec(r: random.Random, lo: int, hi: int, places: int) -> Fraction:
    while True:
        v = Fraction(r.randint(lo * 10**places, hi * 10**places), 10**places)
        if (v * 10**(places - 1)).denominator != 1:  # last decimal digit non-zero
            return v


SUP = {2: "²", 3: "³", 4: "⁴", 5: "⁵"}


# ---------------------------------------------------------------- natural numbers
def g_add(r):
    a, b = r.randint(100, 9999), r.randint(100, 9999)
    return f"Обчисли: {a} + {b}", a + b


def g_sub(r):
    a = r.randint(200, 9999)
    b = r.randint(100, a - 1)
    return f"Обчисли: {a} - {b}", a - b


def g_mul(r):
    a, b = r.randint(12, 999), r.choice([r.randint(2, 9), r.randint(11, 99)])
    return f"Обчисли: {a} × {b}", a * b


def g_div(r):
    d = r.choice([r.randint(2, 9)] * 3 + [r.randint(11, 25)])
    q = r.randint(21, 9999 if d < 10 else 999)
    if r.random() < 0.4:  # quotients with zeros inside, a classic source of errors
        q = int(str(q)[0] + "0" + str(q)[1:]) if len(str(q)) < 4 else q
    return f"Обчисли: {q * d} : {d}", q


def g_order(r):
    b, c = r.randint(2, 19), r.randint(2, 9)
    if r.random() < 0.5:
        a = r.randint(10, 99)
        return f"Обчисли: {a} + {b} × {c}", a + b * c
    a = r.randint(b * c, b * c + 90)
    return f"Обчисли: {a} - {b} × {c}", a - b * c


def g_power(r):
    e = r.choice([2, 2, 2, 3, 3, 4, 5])
    base = {2: r.randint(2, 20), 3: r.randint(2, 10), 4: r.randint(2, 5), 5: r.randint(2, 4)}[e]
    p = base**e
    kind = r.choice(["", "+", "-"])
    if kind == "":
        return f"Обчисли: {base}{SUP[e]}", p
    c = r.randint(1, min(60, p - 1)) if kind == "-" else r.randint(1, 60)
    return f"Обчисли: {base}{SUP[e]} {kind} {c}", p + c if kind == "+" else p - c


def g_round(r):
    place, unit = r.choice([(10, "десятків"), (100, "сотень"), (1000, "тисяч")])
    n = r.randint(place, 999999 if place > 10 else 99999)
    if r.random() < 0.25:  # exactly half way: rounds up
        n = n // place * place + place // 2
    return f"Округли число {n} до {unit}.", (n + place // 2) // place * place


def g_divrem(r):
    d = r.randint(2, 15)
    n = r.randint(d + 1, 400)
    if r.random() < 0.5:
        return f"Знайди остачу від ділення {n} на {d}.", n % d
    return f"Знайди неповну частку від ділення {n} на {d}.", n // d


def g_divtest(r):
    d = r.choice([2, 3, 5, 9, 10])
    nums = [r.randint(100, 999) for _ in range(8)]
    return (f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?",
            sum(1 for x in nums if x % d == 0))


def g_gcd(r):
    g = r.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 20, 25])
    a, b = r.sample(range(1, 13), 2)
    a, b = a * g, b * g
    phr = r.choice(["Знайди найбільший спільний дільник чисел {a} і {b}.", "Знайди НСД чисел {a} і {b}."])
    return phr.format(a=a, b=b), gcd(a, b)


def g_lcm(r):
    a, b = r.sample(range(2, 64), 2)
    if lcm(a, b) > 1000:
        return g_lcm(r)
    phr = r.choice(["Знайди найменше спільне кратне чисел {a} і {b}.", "Знайди НСК чисел {a} і {b}."])
    return phr.format(a=a, b=b), lcm(a, b)


# ---------------------------------------------------------------- decimals
def g_dadd(r):
    a, b = rand_dec(r, 1, 30, r.choice([1, 2])), rand_dec(r, 1, 30, 1)
    return f"Обчисли: {dec(a)} + {dec(b)}", a + b


def g_dsub(r):
    a = rand_dec(r, 3, 40, r.choice([1, 2]))
    b = rand_dec(r, 1, int(a), 1)
    if b >= a:
        return g_dsub(r)
    return f"Обчисли: {dec(a)} - {dec(b)}", a - b


def g_dmul10(r):
    k = r.choice([10, 100, 1000])
    x = r.randint(2, 999) if r.random() < 0.25 else rand_dec(r, 1, 999, r.choice([1, 2, 3]))
    x = Fraction(x)
    if r.random() < 0.5:
        return f"Обчисли: {dec(x)} × {k}", x * k
    return f"Обчисли: {dec(x)} : {k}", x / k


# ---------------------------------------------------------------- fractions
def g_reduce(r):
    g = r.randint(2, 25)
    a, b = r.randint(1, 12), r.randint(2, 15)
    if a >= b or gcd(a, b) != 1:
        return g_reduce(r)
    num, den = a * g, b * g
    t = r.random()
    if t < 0.35:
        return f"Скороти дріб {num}/{den} повністю. Який чисельник має скорочений дріб?", a
    if t < 0.7:
        return f"Скороти дріб {num}/{den} повністю. Який знаменник має скорочений дріб?", b
    return f"На яке найбільше число можна скоротити дріб {num}/{den}?", g


def g_mixed(r):
    d = r.randint(2, 12)
    n = r.randint(d + 1, 12 * d)
    if n % d == 0:
        return g_mixed(r)
    if r.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {n}/{d}.", n // d
    return (f"Запиши неправильний дріб {n}/{d} мішаним числом. Яка в нього дробова частина?",
            Fraction(n % d, d))


# ---------------------------------------------------------------- equations
def g_eq_add(r):
    x, a = r.randint(5, 600), r.randint(5, 600)
    t = r.randint(0, 3)
    if t == 0:
        return f"Розв'яжи рівняння: x + {a} = {x + a}", x
    if t == 1:
        return f"Розв'яжи рівняння: {a} + x = {x + a}", x
    if t == 2:
        return f"Розв'яжи рівняння: x - {a} = {x}", x + a
    return f"Розв'яжи рівняння: {x + a} - x = {a}", x


def g_eq_mul(r):
    x, a = r.randint(2, 60), r.randint(2, 12)
    t = r.randint(0, 3)
    if t == 0:
        return f"Розв'яжи рівняння: x × {a} = {x * a}", x
    if t == 1:
        return f"Розв'яжи рівняння: {a} × x = {x * a}", x
    if t == 2:
        return f"Розв'яжи рівняння: x : {a} = {x}", x * a
    return f"Розв'яжи рівняння: {x * a} : x = {a}", x


# ---------------------------------------------------------------- units
LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1_000_000}
LEN_ACC = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
LEN_LOC = {"мм": "міліметрах", "см": "сантиметрах", "дм": "дециметрах", "м": "метрах", "км": "кілометрах"}
MASS = {"г": 1, "кг": 1000, "ц": 100_000, "т": 1_000_000}
MASS_ACC = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
MASS_LOC = {"г": "грамах", "кг": "кілограмах", "ц": "центнерах", "т": "тоннах"}
TIME = {"с": 1, "хв": 60, "год": 3600, "доб": 86400}
TIME_ACC = {"с": "секунди", "хв": "хвилини", "год": "години", "доб": "доби"}
TIME_LOC = {"с": "секундах", "хв": "хвилинах", "год": "годинах"}


def _convert(r, table, acc, loc, compound_pairs):
    if r.random() < 0.35:
        big, small = r.choice(compound_pairs)
        ratio = table[big] // table[small]
        x, y = r.randint(1, 20), r.randint(1, ratio - 1)
        return f"Запиши в {loc[small]}: {x} {big} {y} {small}.", x * ratio + y
    u1, u2 = r.sample([u for u in table if u in acc and u != "доб"], 2)
    ratio = Fraction(table[u1], table[u2])
    if ratio > 1:  # to smaller unit
        x = r.randint(1, 60)
    else:
        x = r.randint(1, 60) * ratio.denominator
    if x * ratio > 10_000_000:
        return _convert(r, table, acc, loc, compound_pairs)
    return f"Переведи {x} {u1} у {acc[u2]}.", x * ratio


def g_len(r):
    return _convert(r, LEN, LEN_ACC, LEN_LOC, [("км", "м"), ("м", "см"), ("м", "дм"), ("дм", "см"), ("см", "мм"), ("м", "мм")])


def g_mass(r):
    return _convert(r, MASS, MASS_ACC, MASS_LOC, [("кг", "г"), ("т", "кг"), ("т", "ц"), ("ц", "кг")])


def g_time(r):
    if r.random() < 0.15:
        d = r.randint(1, 9)
        return f"Переведи {d} {plural(d, 'добу', 'доби', 'діб')} у години.", d * 24
    return _convert(r, TIME, TIME_ACC, TIME_LOC, [("год", "хв"), ("хв", "с")])


# ---------------------------------------------------------------- geometry
UNITS = ["мм", "см", "дм", "м", "км"]


def g_area(r):
    u, a = r.choice(UNITS), r.randint(2, 40)
    if r.random() < 0.6:
        obj = r.choice(["квадрата", "квадратної ділянки", "квадратного аркуша", "квадратної кімнати", "квадратної плитки"])
        return f"Площа {obj} дорівнює {a * a} {u}². Знайди довжину сторони.", a
    b = r.randint(2, 40)
    if r.random() < 0.5:
        return f"Довжина прямокутника {a} {u}, ширина {b} {u}. Знайди його площу в {u}².", a * b
    return f"Площа прямокутника дорівнює {a * b} {u}², а його довжина {a} {u}. Знайди ширину.", b


def g_perim(r):
    u, a = r.choice(UNITS), r.randint(2, 90)
    if r.random() < 0.6:
        obj = r.choice(["квадрата", "квадратної ділянки", "квадратного аркуша", "квадратного саду"])
        return f"Периметр {obj} дорівнює {4 * a} {u}. Знайди довжину сторони.", a
    b = r.randint(2, 90)
    if r.random() < 0.5:
        return f"Довжина прямокутника {a} {u}, ширина {b} {u}. Знайди його периметр.", 2 * (a + b)
    return f"Периметр прямокутника {2 * (a + b)} {u}, а його довжина {a} {u}. Знайди ширину.", b


def g_vol(r):
    u = r.choice(["см", "дм", "м"])
    t = r.random()
    if t < 0.4:
        s, h = r.randint(2, 90), r.randint(2, 15)
        return (f"Об'єм прямокутного паралелепіпеда дорівнює {s * h} {u}³, площа його основи {s} {u}². "
                f"Знайди висоту."), h
    if t < 0.65:
        a = r.randint(2, 15)
        return f"Знайди об'єм куба з ребром {a} {u}.", a**3
    a, b, c = r.randint(2, 20), r.randint(2, 20), r.randint(2, 15)
    obj = r.choice(["Ящик", "Акваріум", "Басейн", "Контейнер", "Бак", "Коробка"])
    poss = "її" if obj in ("Коробка",) else "його"
    return (f"{obj} має форму прямокутного паралелепіпеда з довжиною {a} {u}, шириною {b} {u} і висотою {c} {u}. "
            f"Знайди {poss} об'єм."), a * b * c


# ---------------------------------------------------------------- percent, average
def g_pct(r):
    p = r.choice([5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80])
    whole = r.randint(2, 60) * (100 // gcd(p, 100))
    part = whole * p // 100
    t = r.randint(0, 5)
    if t == 0:
        return f"Знайди {p}% від числа {whole}.", part
    if t == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", whole
    if t == 2:
        return f"Ціна товару {whole} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", part
    if t == 3:
        return f"Знижка становить {p}% від ціни, і це {part} грн. Скільки гривень коштував товар без знижки?", whole
    if t == 4:
        return f"Книжка має {whole} сторінок. Учень прочитав {p}% книжки. Скільки сторінок він прочитав?", part
    return f"Туристи пройшли {p}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?", whole


def g_avg(r):
    k = r.randint(2, 6)
    mean = r.randint(5, 90)
    nums = [mean + r.randint(-mean + 1, 15) for _ in range(k - 1)]
    last = mean * k - sum(nums)
    if last <= 0:
        return g_avg(r)
    nums.append(last)
    r.shuffle(nums)
    t = r.randint(0, 3)
    if t == 0:
        lst = ", ".join(map(str, nums[:-1])) + f" і {nums[-1]}"
        return f"Знайди середнє арифметичне чисел {lst}.", mean
    unit, text = r.choice([
        ("кг", "Маса кількох кавунів: {l}. Знайди середню масу кавуна в кілограмах."),
        ("°C", "Температура повітря протягом кількох днів: {l}. Знайди середню температуру в градусах Цельсія."),
        ("л", "У кількох бідонах було молока: {l}. Скільки літрів молока в середньому було в одному бідоні?"),
        ("см", "Учні виміряли довжини своїх олівців: {l}. Знайди середню довжину олівця в сантиметрах."),
    ])
    return text.format(l=", ".join(f"{x} {unit}" for x in nums)), mean


# ---------------------------------------------------------------- motion
MOVERS = [("Автомобіль", "їде", "км", "год"), ("Потяг", "рухається", "км", "год"), ("Катер", "пливе", "км", "год"),
          ("Велосипедист", "їде", "км", "год"), ("Пішохід", "йде", "м", "хв"), ("Бігун", "біжить", "м", "с"),
          ("Літак", "летить", "км", "год"), ("Плавець", "пливе", "м", "хв"), ("Равлик", "повзе", "см", "хв")]
T_ACC = {"год": "годин", "хв": "хвилин", "с": "секунд"}


def g_motion(r):
    who, verb, d, t = r.choice(MOVERS)
    v, time = r.randint(2, 90 if who != "Літак" else 900), r.randint(2, 12)
    s = v * time
    k = r.randint(0, 3)
    if k == 0:
        return f"{who} {verb} рівномірно й долає {s} {d} за {time} {t}. Знайди швидкість руху в {d}/{t}.", v
    if k == 1:
        return f"{who} {verb} зі сталою швидкістю {v} {d}/{t}. Яку відстань подолано за {time} {t}? Відповідь дай у {d}.", s
    if k == 2:
        return f"{who} {verb} зі сталою швидкістю {v} {d}/{t}. Весь шлях становить {s} {d}. Скільки {T_ACC[t]} триває рух?", time
    v2 = r.randint(2, 90)
    pair = r.choice(["вийшли два пішоходи", "виїхали два автомобілі", "вирушили два потяги", "виїхали два велосипедисти"])
    d, t = ("м", "хв") if "пішоходи" in pair else ("км", "год")
    return (f"Назустріч одне одному одночасно {pair}. Швидкість першого {v} {d}/{t}, швидкість другого {v2} {d}/{t}. "
            f"Вони зустрілися через {time} {t}. Яка була початкова відстань між ними, у {d}?"), (v + v2) * time


# ---------------------------------------------------------------- word problems
def g_word1(r):
    a, b = r.randint(100, 999), r.randint(10, 99)
    k = r.randint(0, 7)
    if k == 0:
        return (f"На першій полиці {a} {plural(a, 'книжка', 'книжки', 'книжок')}, а на другій {b + a} "
                f"{plural(b + a, 'книжка', 'книжки', 'книжок')}. Скільки книжок на двох полицях разом?"), a + b + a
    if k == 1:
        return f"У саду росло {a} {plural(a, 'дерево', 'дерева', 'дерев')}. Узимку зрізали {b} {plural(b, 'дерево', 'дерева', 'дерев')}. Скільки дерев залишилося?", a - b
    if k == 2:
        c, n = r.randint(5, 60), r.randint(2, 15)
        return f"Один квиток коштує {c} грн. Скільки гривень треба заплатити за {n} {plural(n, 'квиток', 'квитки', 'квитків')}?", c * n
    if k == 3:
        c, n = r.randint(5, 60), r.randint(2, 15)
        return f"Заплатили {c * n} грн за {n} {plural(n, 'зошит', 'зошити', 'зошитів')}, усі зошити однакові. Скільки гривень коштує один зошит?", c
    if k == 4:
        return f"Довжина першої доріжки {a} м, а довжина другої {a - b} м. На скільки метрів друга доріжка коротша?", b
    if k == 5:
        c, n = r.randint(3, 40), r.randint(2, 12)
        return f"У кожній коробці є {c} {plural(c, 'олівець', 'олівці', 'олівців')}. Усього є {n} {plural(n, 'коробка', 'коробки', 'коробок')}. Скільки олівців у всіх коробках разом?", c * n
    if k == 6:
        c, n = r.randint(3, 40), r.randint(2, 12)
        return f"Порівну розклали {c * n} {plural(c * n, 'горіх', 'горіхи', 'горіхів')} у {n} {plural(n, 'мішечок', 'мішечки', 'мішечків')}. Скільки горіхів у кожному мішечку?", c
    c, n = r.randint(3, 25), r.randint(2, 30)
    return f"Щоб наповнити бочку на {c * n} л, носять воду відром на {c} л. Скільки відер води потрібно?", n


def g_word2(r):
    k = r.randint(0, 6)
    if k == 0:
        a = r.randint(300, 999)
        b, c = r.randint(20, a // 2), r.randint(20, a // 2)
        return f"Довжина мотузки {a} см. Спершу відрізали {b} см, а потім ще {c} см. Скільки сантиметрів мотузки лишилося?", a - b - c
    if k == 1:
        a, b = r.randint(100, 900), r.randint(10, 300)
        c = r.randint(10, a + b)
        return f"У бочці було {a} л води. Долили ще {b} л, а потім використали {c} л. Скільки літрів води стало в бочці?", a + b - c
    if k == 2:
        n, m, extra = r.randint(2, 15), r.randint(3, 30), r.randint(1, 40)
        return (f"Купили {n} {plural(n, 'пакет', 'пакети', 'пакетів')}. У кожному пакеті є {m} {plural(m, 'груша', 'груші', 'груш')}, "
                f"а ще окремо є {extra} {plural(extra, 'груша', 'груші', 'груш')}. Скільки всього груш?"), n * m + extra
    if k == 3:
        n1, p1, n2, p2 = r.randint(2, 20), r.randint(5, 80), r.randint(2, 20), r.randint(5, 80)
        return (f"Купили {n1} {plural(n1, 'зошит', 'зошити', 'зошитів')} по {p1} грн кожен і {n2} {plural(n2, 'ручку', 'ручки', 'ручок')} "
                f"по {p2} грн кожна. Скільки гривень заплатили за всю покупку?"), n1 * p1 + n2 * p2
    if k == 4:
        boxes = r.randint(2, 12)
        each = r.randint(10, 60)
        a = r.randint(50, 500)
        b = boxes * each - a
        if b <= 0:
            return g_word2(r)
        return (f"Першого дня зібрали {a} кг огірків, другого дня зібрали {b} кг. Усі огірки порівну розклали у "
                f"{boxes} {plural(boxes, 'ящик', 'ящики', 'ящиків')}. Скільки кілограмів огірків у кожному ящику?"), each
    if k == 5:
        rows, seats = r.randint(5, 30), r.randint(8, 30)
        free = r.randint(1, rows * seats - 1)
        return (f"У залі {rows} рядів, у кожному ряду {seats} місць. Вільними залишилося {free} "
                f"{plural(free, 'місце', 'місця', 'місць')}. Скільки місць зайнято?"), rows * seats - free
    t1, v1, t2, v2 = r.randint(2, 6), r.randint(3, 6), r.randint(2, 6), r.randint(3, 6)
    return (f"Туристи в перший день йшли {t1} год зі швидкістю {v1} км/год, а в другий день {t2} год зі швидкістю "
            f"{v2} км/год. Скільки кілометрів вони пройшли за два дні?"), t1 * v1 + t2 * v2


GENERATORS = {
    "N-ADD-MULTI": g_add, "N-SUB-MULTI": g_sub, "N-MUL-MULTI": g_mul, "N-DIV-MULTI": g_div, "N-ORDER": g_order,
    "N-POWER": g_power, "N-ROUND": g_round, "N-DIVREM": g_divrem, "N-DIVTEST": g_divtest, "N-GCD": g_gcd,
    "N-LCM": g_lcm, "D-ADD": g_dadd, "D-SUB": g_dsub, "D-MUL10": g_dmul10, "F-REDUCE": g_reduce, "F-MIXED": g_mixed,
    "EQ-ADD-SUB": g_eq_add, "EQ-MUL": g_eq_mul, "U-LEN": g_len, "U-MASS": g_mass, "U-TIME": g_time,
    "G-AREA": g_area, "G-PERIM": g_perim, "G-VOL": g_vol, "P-PCT": g_pct, "AVG": g_avg, "MOTION": g_motion,
    "WORD-1": g_word1, "WORD-2": g_word2,
}


def generate(per_skill: int = 150, seed: int = 0, exclude: set[str] | None = None) -> list[dict]:
    """New problems with exact answers. `exclude` = statements that must not be produced
    (validation and test statements), so synthetic data never contains those problems."""
    r = random.Random(seed)
    exclude = exclude or set()
    rows, seen = [], set()
    for skill, gen in GENERATORS.items():
        made, tries = 0, 0
        while made < per_skill and tries < per_skill * 50:
            tries += 1
            st, ans = gen(r)
            if st in seen or st in exclude:
                continue
            seen.add(st)
            rows.append({"id": f"syn{len(rows):05d}", "skill": skill, "skill_title": SKILL_TITLES[skill],
                         "statement": st, "answer": format_value(Fraction(ans), st), "source": "synthetic"})
            made += 1
    return rows
