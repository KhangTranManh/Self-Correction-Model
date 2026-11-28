"""Trusted contract-derived oracle pairs and bounded input generators.

No dataset solution/test is executed or used as an expected-value source.
These pairs validate finite inputs, not arbitrary performance guarantees.
"""
from collections import Counter, deque
from functools import lru_cache
import itertools
import math
import re

from review_source_batch1 import (anagram_oracle, anagram_crosscheck,
    total_oracle, total_crosscheck, faro_oracle, faro_crosscheck,
    likes_oracle, likes_crosscheck)


def rotated(a):
    if a == sorted(a): return 'A'
    if a == sorted(a, reverse=True): return 'D'
    return 'RA' if sum(x > y for x, y in zip(a, a[1:] + a[:1])) == 1 else 'RD'


def rotated_ref(a):
    for label, target in [('A', sorted(a)), ('D', sorted(a, reverse=True))]:
        if a == target: return label
    for k in range(1, len(a)):
        row = a[k:] + a[:k]
        if row == sorted(a): return 'RA'
        if row == sorted(a, reverse=True): return 'RD'
    raise ValueError('outside guaranteed sorted/rotated domain')


def eureka(a, b):
    return [n for n in range(a, b + 1)
            if sum(int(d) ** i for i, d in enumerate(str(n), 1)) == n]


def eureka_ref(a, b):
    result = []
    for n in range(a, b + 1):
        digits, current = [], n
        while current:
            current, digit = divmod(current, 10)
            digits.insert(0, digit)
        if sum(pow(d, i + 1) for i, d in enumerate(digits)) == n:
            result.append(n)
    return result


def interleave(*rows):
    return [row[i] if i < len(row) else None
            for i in range(max(map(len, rows), default=0)) for row in rows]


def interleave_ref(*rows):
    return list(itertools.chain.from_iterable(itertools.zip_longest(*rows)))


def cubes_ref(n):
    return sum(all(0 < c < n - 1 for c in xyz)
               for xyz in itertools.product(range(n), repeat=3))


def middle_ref(s):
    row = list(s)
    while len(row) > 2:
        row = row[1:-1]
    return ''.join(row)


def josephus(n, k):
    last = 0
    for size in range(1, n + 1): last = (last + k) % size
    return last + 1


def josephus_ref(n, k):
    people, index = list(range(1, n + 1)), 0
    while len(people) > 1:
        index = (index + k - 1) % len(people)
        people.pop(index)
    return people[0]


def charcheck(text, maximum, spaces):
    value = text if spaces else text.replace(' ', '')
    return [len(value) <= maximum, value[:maximum]]


def charcheck_ref(text, maximum, spaces):
    chars = [c for c in text if spaces or c != ' ']
    return [sum(1 for _ in chars) <= maximum,
            ''.join(c for i, c in enumerate(chars) if i < maximum)]


def is_zero(value):
    return type(value) in (int, float) and value == 0


def zeros(row):
    return [x for x in row if not is_zero(x)] + [x for x in row if is_zero(x)]


def zeros_ref(row):
    row = list(row)
    remaining = len(row)
    index = 0
    while index < remaining:
        if is_zero(row[index]):
            row.append(row.pop(index))
            remaining -= 1
        else: index += 1
    return row


def parse_runs(s):
    if not isinstance(s, str): return 'Please enter a valid string'
    return ''.join(encode_run(c, list(g)) for c, g in itertools.groupby(s))


def encode_run(c, group):
    return c * len(group) if len(group) <= 2 else c * 2 + '[' + c * (len(group) - 2) + ']'


def parse_runs_ref(s):
    if not isinstance(s, str): return 'Please enter a valid string'
    return re.sub(r'([A-Za-z])\1{2,}', lambda m: m[0][:2] + '[' + m[0][2:] + ']', s)


def sheep_ref(a, b, total):
    for group in (*a, *b): total -= group
    return total


def grade(a, b, c):
    score = (a + b + c) / 3
    for lower, letter in [(90, 'A'), (80, 'B'), (70, 'C'), (60, 'D')]:
        if score >= lower: return letter
    return 'F'


def grade_ref(a, b, c):
    total = a + b + c
    return 'FDCBA'[sum(total >= t for t in (180, 210, 240, 270))]


def sabb(s, value, happiness):
    return 'Sabbatical! Boom!' if value + happiness + sum(c in 'sabatical' for c in s) > 22 else 'Back to your desk, boy.'


def sabb_ref(s, value, happiness):
    score = value + happiness
    for c in set('sabbatical'): score += s.count(c)
    return ['Back to your desk, boy.', 'Sabbatical! Boom!'][score > 22]


def parity_sort(a):
    odd = iter(sorted(x for x in a if x % 2))
    even = iter(sorted((x for x in a if x % 2 == 0), reverse=True))
    return [next(odd) if x % 2 else next(even) for x in a]


def parity_sort_ref(a):
    result = list(a)
    for parity in (0, 1):
        positions = [i for i, x in enumerate(a) if x % 2 == parity]
        values = [a[i] for i in positions]
        for i in range(len(values)):
            for j in range(i + 1, len(values)):
                if (values[i] > values[j]) if parity else (values[i] < values[j]):
                    values[i], values[j] = values[j], values[i]
        for i, value in zip(positions, values): result[i] = value
    return result


def digitsum(n):
    total = 0
    while n:
        n, d = divmod(n, 10)
        total += d
    return total


def minmax(l, d, x):
    row = [n for n in range(l, d + 1) if sum(map(int, str(n))) == x]
    return [row[0], row[-1]]


def minmax_ref(l, d, x):
    while digitsum(l) != x: l += 1
    while digitsum(d) != x: d -= 1
    return [l, d]


def increasing(n):
    @lru_cache(None)
    def visit(x):
        if x == 1: return True
        if x < 1: return False
        return (x % 3 == 0 and visit(x // 3)) or (x > 5 and visit(x - 5))
    return visit(n)


def increasing_ref(n):
    reachable = {1}
    for x in range(1, n + 1):
        if x in reachable:
            if 3 * x <= n: reachable.add(3 * x)
            if x + 5 <= n: reachable.add(x + 5)
    return n in reachable


def unmatched(a):
    return next(x for x in a if -x not in a)


def unmatched_ref(a):
    values = set(a)
    return next(x for x in values if x != 0 and len(values.intersection({x, -x})) == 1)


def beer(bonus, price):
    level, spent = 0, 0
    while spent + (level + 1) ** 2 * price <= bonus:
        level += 1
        spent += level ** 2 * price
    return level


def beer_ref(bonus, price):
    return max(n for n in range(100) if n * (n + 1) * (2 * n + 1) * price <= 6 * bonus)


def hotel(s, day):
    while day > s:
        day -= s
        s += 1
    return s


def hotel_ref(s, day):
    size = s
    while (size * (size + 1) - (s - 1) * s) // 2 < day: size += 1
    return size


def afraid(day, n):
    return {'Monday': n == 12, 'Tuesday': n > 95, 'Wednesday': n == 34,
            'Thursday': n == 0, 'Friday': n % 2 == 0, 'Saturday': n == 56,
            'Sunday': abs(n) == 666}[day]


def afraid_ref(day, n):
    if day == 'Tuesday': return n >= 96
    if day == 'Friday': return n // 2 * 2 == n
    return n in {'Monday': [12], 'Wednesday': [34], 'Thursday': [0],
                 'Saturday': [56], 'Sunday': [-666, 666]}[day]


def swap(s, n):
    bits, i, result = bin(n)[2:], 0, []
    for c in s:
        if c.isascii() and c.isalpha():
            result.append(c.swapcase() if bits[i % len(bits)] == '1' else c)
            i += 1
        else: result.append(c)
    return ''.join(result)


def swap_ref(s, n):
    bits = [bool(n & (1 << k)) for k in range(max(1, n.bit_length()) - 1, -1, -1)]
    flags = itertools.cycle(bits)
    result = []
    for c in s:
        if c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ' and next(flags):
            c = c.lower() if c.isupper() else c.upper()
        result.append(c)
    return ''.join(result)


def convert(s):
    return ''.join(chr(int(s[i:i + 2])) for i in range(0, len(s), 2))


def convert_ref(s):
    table = {str(i + 65): c for i, c in enumerate('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}
    return ''.join(table[a + b] for a, b in zip(s[::2], s[1::2]))


def tickets(a, position):
    target = a[position]
    return sum(min(n, target if i <= position else target - 1) for i, n in enumerate(a))


def tickets_ref(a, position):
    queue = deque(enumerate(a))
    time = 0
    while queue:
        i, count = queue.popleft()
        time += 1
        if i == position and count == 1: return time
        if count > 1: queue.append((i, count - 1))


def uniq(a):
    return [[value, len(list(group))] for value, group in itertools.groupby(a)]


def uniq_ref(a):
    result = []
    for x in a:
        if result and result[-1][0] == x: result[-1][1] += 1
        else: result.append([x, 1])
    return result


def sort_letters(s):
    letters = iter(sorted((c for c in s if c.isascii() and c.isalpha()), key=str.lower))
    return ''.join(next(letters) if c.isascii() and c.isalpha() else c for c in s)


def sort_letters_ref(s):
    positions = [i for i, c in enumerate(s) if c in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ']
    letters = [s[i] for i in positions]
    ordered = []
    for lower in 'abcdefghijklmnopqrstuvwxyz':
        ordered.extend(c for c in letters if c.lower() == lower)
    result = list(s)
    for i, c in zip(positions, ordered): result[i] = c
    return ''.join(result)


def multiple_ref(divisor, bound):
    while bound % divisor: bound -= 1
    return bound


def palindrome_rotation(s):
    return any((s[i:] + s[:i]) == (s[i:] + s[:i])[::-1] for i in range(1, len(s) + 1))


def palindrome_rotation_ref(s):
    for i in range(len(s)):
        if all(s[(i + j) % len(s)] == s[(i - j - 1) % len(s)] for j in range(len(s))):
            return True
    return False


def problem_ref(x):
    if isinstance(x, str): return 'Error'
    result = 6
    for _ in range(50): result += x
    return result


PAIRS = {
    8: (anagram_oracle, anagram_crosscheck), 43: (total_oracle, total_crosscheck),
    44: (faro_oracle, faro_crosscheck), 62: (likes_oracle, likes_crosscheck),
    142: (rotated, rotated_ref), 219: (eureka, eureka_ref),
    239: (interleave, interleave_ref), 302: (lambda n: max(0, n - 2) ** 3, cubes_ref),
    344: (lambda s: s[(len(s) - 1) // 2:len(s) // 2 + 1], middle_ref),
    358: (josephus, josephus_ref), 382: (charcheck, charcheck_ref),
    413: (zeros, zeros_ref), 433: (parse_runs, parse_runs_ref),
    450: (lambda a, b, total: total - sum(a) - sum(b), sheep_ref),
    473: (grade, grade_ref), 550: (sabb, sabb_ref), 565: (parity_sort, parity_sort_ref),
    772: (minmax, minmax_ref), 836: (increasing, increasing_ref),
    842: (unmatched, unmatched_ref), 935: (beer, beer_ref), 938: (hotel, hotel_ref),
    950: (afraid, afraid_ref), 1049: (swap, swap_ref), 1051: (convert, convert_ref),
    1054: (tickets, tickets_ref), 1151: (uniq, uniq_ref), 1157: (sort_letters, sort_letters_ref),
    1167: (lambda d, b: b // d * d, multiple_ref),
    1196: (palindrome_rotation, palindrome_rotation_ref),
    1241: (lambda x: 'Error' if isinstance(x, str) else x * 50 + 6, problem_ref),
}

HOLDS = {
    42: 'Equation grammar and non-unique-solution behavior unspecified.',
    134: 'Positive-coordinate domain and exact numerical/rounding tolerance need an explicit verifier amendment.',
    192: 'Order of the two species in the returned array is not explicitly labelled.',
    330: 'The three required formulas are absent from captured contract.',
    363: 'Full-domain runtime envelope up to 10**15 not yet validated for either oracle.',
    408: 'Teaspoon example changes tsp to tbsp and omits the stated appended measurement.',
    611: 'Behavior at exactly 20 percent changes is unspecified.',
    650: 'Complete integer Roman encoding conventions require further contract review.',
    774: 'Required object properties and evaluation operations are missing.',
    946: 'Independent exact primality oracle validation up to exponent 2000 remains pending.',
    971: 'Semantic duplicate of Phase 16 reverse_words task (position 113); exclude from new-task pilot.',
}


def sample(key, r):
    word = lambda lo=1, hi=18: ''.join(r.choice('aAbBC') for _ in range(r.randint(lo, hi)))
    ints = lambda: [r.randint(-9, 9) for _ in range(r.randint(0, 12))]
    if key == 8:
        a = word(); return [a, a[::-1].swapcase() if r.randrange(2) else word()]
    if key == 43: return [[r.randint(-20, 20) for _ in range(r.randint(1, 10))]]
    if key == 44: return [2 * r.randint(1, 1000)]
    if key == 62: return [[word(1, 5) for _ in range(r.randint(0, 10))]]
    if key == 142:
        a = r.sample(range(-50, 51), r.randint(3, 12)); a.sort(reverse=bool(r.randrange(2)))
        k = r.randrange(len(a)); return [a[k:] + a[:k]]
    if key == 219:
        a = r.randint(1, 1000); return [a, a + r.randint(0, 300)]
    if key == 239: return [ints() for _ in range(r.randint(1, 5))]
    if key == 302: return [r.randint(1, 40)]
    if key == 344: return [word()]
    if key == 358: return [r.randint(1, 80), r.randint(1, 30)]
    if key == 382: return [word() + ' ' + word(), r.randint(0, 30), bool(r.randrange(2))]
    if key == 413: return [[r.choice([False, True, 0, 0.0, -2, 1, 'a', '0']) for _ in range(r.randint(0, 15))]]
    if key == 433:
        return [r.choice([None, 42, [], {}]) if r.randrange(8) == 0 else ''.join(r.choice('aAb') * r.randint(1, 7) for _ in range(r.randint(0, 8)))]
    if key == 450:
        a, b = [[r.randint(1, 20) for _ in range(r.randint(0, 8))] for _ in range(2)]
        return [a, b, sum(a) + sum(b) + r.randint(0, 50)]
    if key == 473: return [r.randint(0, 100) for _ in range(3)]
    if key == 550: return [word().lower(), r.randint(0, 30), r.randint(0, 30)]
    if key == 565: return [ints()]
    if key == 772:
        l = r.randint(1, 9700); d = l + r.randint(0, 300)
        return [l, d, digitsum(r.randint(l, d))]
    if key == 836: return [r.randint(1, 400)]
    if key == 842:
        magnitudes = r.sample(range(1, 50), r.randint(2, 8)); unique = magnitudes.pop()
        a = [v for m in magnitudes for v in (m, -m)]
        a += [unique * r.choice([-1, 1])] * r.randint(1, 3); r.shuffle(a); return [a]
    if key == 935: return [r.randint(0, 2000), r.randint(1, 25)]
    if key == 938: return [r.randint(1, 50), r.randint(1, 3000)]
    if key == 950: return [r.choice(['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']), r.choice([0, 12, 34, 56, 95, 96, 666, -666, r.randint(-100, 100)])]
    if key == 1049: return [word() + ' ! ' + word(), r.randint(0, 10000)]
    if key == 1051: return [''.join(str(r.randint(65, 90)) for _ in range(r.randint(1, 12)))]
    if key == 1054:
        a = [r.randint(1, 15) for _ in range(r.randint(1, 15))]; return [a, r.randrange(len(a))]
    if key == 1151: return [[r.choice(['a', 'b', 'c']) for _ in range(r.randint(0, 30))]]
    if key == 1157: return [''.join(r.choice('aAbBcC !?123') for _ in range(r.randint(1, 30))) ]
    if key == 1167:
        d = r.randint(1, 50); return [d, r.randint(d, 1000)]
    if key == 1196: return [word().lower()]
    if key == 1241: return [word() if r.randrange(2) else r.randint(-1000, 1000)]
    raise KeyError(key)
