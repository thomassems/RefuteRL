"""Two modular power conditions at once (hard tier only).

    "There is no integer n >= 1 such that a^n + c is divisible by m1
     and b^n + d is divisible by m2."

Reference solution, which no single library call does:

1. Discrete log for the first condition: n = x1 (mod o1), where o1 is the
   order of a mod m1.
2. Same for the second: n = x2 (mod o2).
3. Combine with the generalized Chinese remainder theorem. o1 and o2 usually
   share factors, and sometimes the two conditions have no common solution.
4. The smallest positive result is the first counterexample.

A half-smart shortcut solves step 1 and then steps through n = x1, x1 + o1,
x1 + 2*o1, ... checking the second condition. Both moduli are large so this
takes billions of steps, and claims the shortcut could solve within budget
from either side are rejected.
"""

import random
from collections.abc import Iterator

from sympy import nextprime
from sympy.ntheory import n_order
from sympy.ntheory.modular import solve_congruence

from refuterl.generator.base import GeneratedClaim, in_tier
from refuterl.generator.modpow import first_counterexample

TIERS = ("hard",)
MODULUS_RANGE = (10**9, 10**12)
MIN_SHORTCUT_STEPS = 10**9
MAX_ATTEMPTS = 10_000


def solve(a: int, c: int, m1: int, b: int, d: int, m2: int) -> int | None:
    """Smallest n >= 1 satisfying both conditions, or None if there is none."""
    x1 = first_counterexample(a, c, m1)
    x2 = first_counterexample(b, d, m2)
    if x1 is None or x2 is None:
        return None
    combined = solve_congruence((x1, n_order(a, m1)), (x2, n_order(b, m2)))
    if combined is None:
        return None
    r, modulus = combined
    return int(r) or int(modulus)


def shortcut_steps(n: int, a: int, c: int, m1: int, b: int, d: int, m2: int) -> int:
    """Steps the one-discrete-log-then-step shortcut needs, from the cheaper side."""
    x1, x2 = first_counterexample(a, c, m1), first_counterexample(b, d, m2)
    return min((n - x1) // n_order(a, m1), (n - x2) // n_order(b, m2))


def candidates(tier: str, rng: random.Random) -> Iterator[GeneratedClaim]:
    if tier not in TIERS:
        raise ValueError(f"modpow2 only makes {TIERS} claims")
    lo, hi = MODULUS_RANGE
    for _ in range(MAX_ATTEMPTS):
        m1, m2 = (int(nextprime(rng.randrange(lo, hi))) for _ in range(2))
        if m1 == m2:
            continue
        a, b = rng.randrange(2, 13), rng.randrange(2, 13)
        c, d = rng.randrange(1, 100), rng.randrange(1, 100)
        n = solve(a, c, m1, b, d, m2)
        if n is None or not in_tier(n, tier):
            continue
        if shortcut_steps(n, a, c, m1, b, d, m2) < MIN_SHORTCUT_STEPS:
            continue
        yield GeneratedClaim(
            id=f"modpow2_a{a}_c{c}_m{m1}_b{b}_d{d}_m{m2}",
            statement=(
                f"There is no integer n >= 1 such that {a}^n + {c} is divisible by {m1} "
                f"and {b}^n + {d} is divisible by {m2}"
            ),
            candidate_type="int",
            difficulty=tier,
            source="templated",
            known_counterexample=n,
            check_body=(
                f"    first = (pow({a}, n, {m1}) + {c}) % {m1} == 0\n"
                f"    second = (pow({b}, n, {m2}) + {d}) % {m2} == 0\n"
                f"    return first and second"
            ),
            note="First counterexample found by two discrete logs combined with CRT.",
        )
