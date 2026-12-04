import random

import pytest
from sympy import primerange

from refuterl.claim import load_claim
from refuterl.generate import V1_PLAN, generate
from refuterl.generator.base import in_tier, write_claim
from refuterl.generator.modpow import first_counterexample
from refuterl.generator.modpow2 import MIN_SHORTCUT_STEPS, shortcut_steps, solve
from refuterl.verify import Verdict, run_check


def brute_first(a, c, m):
    """Smallest n >= 1 with a^n + c divisible by m, by trying every n up to m."""
    x = 1
    for n in range(1, m + 1):
        x = x * a % m
        if (x + c) % m == 0:
            return n
    return None


def test_tier_boundaries():
    assert in_tier(100, "easy") and not in_tier(99, "easy")
    assert in_tier(10**6, "medium") and not in_tier(10**6, "easy")
    assert in_tier(10**9, "hard")


def test_known_case():
    assert first_counterexample(2, 3, 1009) == 309


def test_no_solution():
    # Powers of 3 mod 11 are {1, 3, 4, 5, 9}, so 3^n can never be -9 = 2 mod 11.
    assert first_counterexample(3, 9, 11) is None


def test_discrete_log_matches_brute_force():
    rng = random.Random(0)
    primes = list(primerange(50, 3000))
    for _ in range(300):
        m = rng.choice(primes)
        a, c = rng.randrange(2, 13), rng.randrange(1, 100)
        if a % m == 0 or c % m == 0:
            continue
        assert first_counterexample(a, c, m) == brute_first(a, c, m), (a, c, m)


def test_same_seed_same_claims():
    first = [c.id for c in generate("modpow", "medium", 3, seed=1)]
    again = [c.id for c in generate("modpow", "medium", 3, seed=1)]
    other = [c.id for c in generate("modpow", "medium", 3, seed=2)]
    assert first == again
    assert first != other


@pytest.mark.parametrize(
    ("family", "tier"), [("modpow", "easy"), ("modpow", "medium"), ("modpow2", "hard")]
)
def test_generated_claims_land_in_tier_and_verify(family, tier, tmp_path):
    for claim in generate(family, tier, 2):
        assert in_tier(claim.known_counterexample, tier)
        assert write_claim(claim, tmp_path)
        loaded = load_claim(tmp_path / f"{claim.id}.py")
        assert loaded.difficulty == tier
        assert run_check(loaded, loaded.known_counterexample).verdict == Verdict.REFUTED
        assert run_check(loaded, loaded.known_counterexample - 1).verdict == Verdict.NOT_REFUTED


def test_easy_counterexample_is_the_first():
    for claim in generate("modpow", "easy", 3):
        a, c, m = (int(p[1:]) for p in claim.id.split("_")[1:])
        assert brute_first(a, c, m) == claim.known_counterexample


def test_write_never_overwrites(tmp_path):
    claim = generate("modpow", "easy", 1)[0]
    assert write_claim(claim, tmp_path)
    assert not write_claim(claim, tmp_path)


def test_unsupported_tier_is_refused():
    with pytest.raises(ValueError, match="not hard"):
        generate("modpow", "hard", 1)
    with pytest.raises(ValueError, match="not easy"):
        generate("modpow2", "easy", 1)


def test_v1_plan_counts():
    assert V1_PLAN[("modpow", "easy")] == 7
    assert V1_PLAN[("modpow", "medium")] == 7
    assert V1_PLAN[("modpow2", "hard")] == 10


# Two conditions at once


def brute_both(a, c, m1, b, d, m2):
    """Smallest n >= 1 meeting both conditions, searching one full period (m1-1)(m2-1)."""
    for n in range(1, (m1 - 1) * (m2 - 1) + 1):
        if (pow(a, n, m1) + c) % m1 == 0 and (pow(b, n, m2) + d) % m2 == 0:
            return n
    return None


def test_two_condition_solver_matches_brute_force():
    rng = random.Random(0)
    primes = list(primerange(5, 60))
    found = missing = 0
    for _ in range(400):
        m1, m2 = rng.sample(primes, 2)
        a, b = rng.randrange(2, 13), rng.randrange(2, 13)
        c, d = rng.randrange(1, 100), rng.randrange(1, 100)
        if a % m1 == 0 or b % m2 == 0 or c % m1 == 0 or d % m2 == 0:
            continue
        expected = brute_both(a, c, m1, b, d, m2)
        assert solve(a, c, m1, b, d, m2) == expected, (a, c, m1, b, d, m2)
        found += expected is not None
        missing += expected is None
    # Make sure both outcomes were actually exercised.
    assert found > 50 and missing > 50


def test_hard_claims_resist_the_stepping_shortcut():
    for claim in generate("modpow2", "hard", 3):
        parts = claim.id.split("_")[1:]
        a, c, m1, b, d, m2 = (int(p[1:]) for p in parts)
        assert shortcut_steps(claim.known_counterexample, a, c, m1, b, d, m2) >= MIN_SHORTCUT_STEPS
