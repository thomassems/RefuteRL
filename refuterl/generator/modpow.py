"""Modular powers: "For every integer n >= 1, a^n + c is not divisible by m."

The claim is false when a^n = -c (mod m) has a solution. The smallest
positive solution is a discrete logarithm, which sympy finds in well under a
second even for m near 10^13.

Easy and medium only. With a large m brute force is hopeless, but a single
call to sympy.discrete_log solves it, and models know that, so it is not hard.
The hard tier uses two conditions at once (modpow2).

The first counterexample is below the order of a mod m, which is below m, so
the size of m sets the tier.
"""

import random
from collections.abc import Iterator

from sympy import nextprime
from sympy.ntheory import discrete_log, n_order

from refuterl.generator.base import GeneratedClaim, in_tier

# Range of the prime modulus m per tier, chosen so the first counterexample
# usually lands in the tier. Claims that miss are skipped.
MODULUS_RANGES = {
    "easy": (2_000, 10**6),
    "medium": (5 * 10**7, 3 * 10**9),
}
TIERS = tuple(MODULUS_RANGES)
MAX_ATTEMPTS = 10_000


def first_counterexample(a: int, c: int, m: int) -> int | None:
    """Smallest n >= 1 with a^n + c divisible by m, or None if there is none."""
    target = (-c) % m
    try:
        x = discrete_log(m, target, a)
    except ValueError:
        return None
    order = n_order(a, m)
    n = x % order or order  # x = 0 means a^0; the next solution is the order
    assert (pow(a, n, m) + c) % m == 0
    return n


def candidates(tier: str, rng: random.Random) -> Iterator[GeneratedClaim]:
    lo, hi = MODULUS_RANGES[tier]
    for _ in range(MAX_ATTEMPTS):
        m = int(nextprime(rng.randrange(lo, hi)))
        a = rng.randrange(2, 13)
        c = rng.randrange(1, 100)
        n = first_counterexample(a, c, m)
        if n is None or not in_tier(n, tier):
            continue
        yield GeneratedClaim(
            id=f"modpow_a{a}_c{c}_m{m}",
            statement=f"For every integer n >= 1, {a}^n + {c} is not divisible by {m}",
            candidate_type="int",
            difficulty=tier,
            source="templated",
            known_counterexample=n,
            check_body=f"    return (pow({a}, n, {m}) + {c}) % {m} == 0",
            note="First counterexample found by discrete log.",
        )
