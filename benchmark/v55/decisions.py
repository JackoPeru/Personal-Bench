"""Exact bounded-history optimization, counting, and unranking."""


def solve_chain(data, query):
    from functools import lru_cache

    costs, width = data["prices"], data["width"]
    n, alphabet = len(costs), len(costs[0])
    slots = [dict(enumerate(row)) for row in costs]
    pins = dict(query["pins"])
    lower, upper = query["marked"]
    special = data["mark"]
    cancelled = set(query["waive"])
    rules = [[] for _ in costs]
    for i, (terms, low, high, charge) in enumerate(data["rules"]):
        if i not in cancelled:
            end = max(slot for slot, _, _ in terms)
            rules[end].append(
                ([(end - slot, symbol, weight) for slot, symbol, weight in terms], low, high, charge)
            )
    base = alphabet**width

    @lru_cache(maxsize=None)
    def choices(at, recent):
        allowed = slots[at] if at not in pins else (pins[at],)
        result = []
        for digit in allowed:
            total = costs[at][digit]
            extended = recent * alphabet + digit
            for terms, lo, hi, charge in rules[at]:
                value = sum(
                    weight for back, symbol, weight in terms if (extended // alphabet**back) % alphabet == symbol
                )
                if not lo <= value <= hi:
                    if charge is None:
                        break
                    total += charge
            else:
                result.append((digit, extended % base, total))
        return result

    @lru_cache(maxsize=None)
    def best(at, recent, marked):
        if marked > upper or marked + n - at < lower:
            return None, 0
        if at == n:
            return 0, 1
        smallest, count = None, 0
        for digit, after, charge in choices(at, recent):
            future, ways = best(at + 1, after, marked + (digit == special))
            if ways:
                price = future + charge
                if smallest is None or price < smallest:
                    smallest, count = price, ways
                elif price == smallest:
                    count += ways
        return smallest, count

    price, count = best(0, 0, 0)
    words = []
    for rank in query["ranks"]:
        if rank > count:
            words.append(None)
            continue
        recent, marked = 0, 0
        word = []
        for at in range(n):
            want, _ = best(at, recent, marked)
            for digit, after, charge in choices(at, recent):
                current = marked + (digit == special)
                future, ways = best(at + 1, after, current)
                if not ways or charge + future != want:
                    continue
                if rank > ways:
                    rank -= ways
                    continue
                recent, marked = after, current
                word.append(str(digit))
                break
        words.append("".join(word))
    best.cache_clear()
    choices.cache_clear()
    return [price, count, words]


RULES = """Choose one digit at each slot, in slot order. All indices start at
0. prices[i][digit] is its base fee. A rule is [terms,low,high,charge].
Each term [slot,digit,weight] adds weight exactly when that slot has that
digit. When the rule sum is outside [low,high], pay its charge once.
A null charge makes the rule a hard restriction. Negative fees are
permitted. For each query, remove rules at the zero-based waive indices,
enforce every [slot,digit] pin, and require the number of mark digits in
the entire word to lie within the inclusive query.marked bounds.
A rule's last and first slot indices differ by at most width.

Independently for each query minimize total fee. Count all distinct
minimum-fee words exactly, and unrank the listed one-based ranks in
lexical order. Return [minimum_fee,number_of_optimal_words,ranked_words].
Use null for a missing rank. If infeasible, the fee is null, the count
is zero and all requested ranks are null. Digit words are strings."""


def draw_chain(rng, length, alphabet, width, density=1):
    witness = rng.choices(range(alphabet), k=length)
    prices = [rng.choices(range(-3, 5), k=alphabet) for _ in witness]
    marked = min(range(alphabet), key=lambda digit: witness.count(digit))
    rules = []
    for last in range(1, length):
        for _ in range(density):
            pool = range(max(0, last - width), last)
            other = rng.sample(pool, rng.randrange(1, min(len(pool), 4) + 1))
            positions = [*sorted(other), last]
            terms = [[at, rng.randrange(alphabet), rng.choice((-2, -1, 1, 2))] for at in positions]
            have = sum(weight for at, bit, weight in terms if witness[at] == bit)
            if rng.randrange(3) == 0:
                low, high, fee = have - rng.randrange(2), have + rng.randrange(2), None
            else:
                low = have + rng.choice((-1, 0, 1))
                high = low + rng.randrange(3)
                fee = rng.randrange(1, 6)
            rules.append([terms, low, high, fee])
    return {"prices": prices, "width": width, "rules": rules, "mark": marked}, witness
