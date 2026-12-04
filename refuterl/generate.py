"""Generate claim files.

    uv run refuterl-generate --family modpow --tier hard --count 3
    uv run refuterl-generate --v1          # the planned v1 set, rebuilt exactly

The same family, tier, count and seed always produce the same claims.
Existing files are never overwritten.
"""

import argparse
import random
from pathlib import Path
from types import ModuleType

from refuterl.generator import modpow, modpow2
from refuterl.generator.base import TIER_RANGES, GeneratedClaim, write_claim

ROOT = Path(__file__).resolve().parent.parent

# Each family module has TIERS and candidates(tier, rng).
FAMILIES: dict[str, ModuleType] = {
    "modpow": modpow,
    "modpow2": modpow2,
}

# The planned v1 claim set: (family, tier) -> count. Families are added as they are built.
V1_PLAN: dict[tuple[str, str], int] = {
    ("modpow", "easy"): 7,
    ("modpow", "medium"): 7,
    ("modpow2", "hard"): 10,
}


def generate(family: str, tier: str, count: int, seed: int = 1) -> list[GeneratedClaim]:
    """Return `count` distinct claims. String seeds keep this reproducible across runs."""
    module = FAMILIES[family]
    if tier not in module.TIERS:
        raise ValueError(f"{family} makes {', '.join(module.TIERS)} claims, not {tier}")
    rng = random.Random(f"{family}-{tier}-{seed}")
    claims: dict[str, GeneratedClaim] = {}
    for claim in module.candidates(tier, rng):
        claims.setdefault(claim.id, claim)
        if len(claims) == count:
            return list(claims.values())
    raise RuntimeError(f"only found {len(claims)} of {count} {family}/{tier} claims")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Generate RefuteRL claim files.")
    parser.add_argument("--family", choices=sorted(FAMILIES))
    parser.add_argument("--tier", choices=list(TIER_RANGES))
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--v1", action="store_true", help="generate the planned v1 set")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, default=ROOT / "claims" / "number_theory")
    parser.add_argument("--dry-run", action="store_true", help="print claims, write nothing")
    args = parser.parse_args(argv)

    if args.v1:
        jobs = list(V1_PLAN.items())
    elif args.family and args.tier and args.tier not in FAMILIES[args.family].TIERS:
        parser.error(f"{args.family} supports tiers: {', '.join(FAMILIES[args.family].TIERS)}")
    elif args.family and args.tier:
        jobs = [((args.family, args.tier), args.count)]
    else:
        parser.error("pass --v1, or both --family and --tier")

    written = skipped = 0
    for (family, tier), count in jobs:
        for claim in generate(family, tier, count, args.seed):
            if args.dry_run:
                print(f"{claim.id}  [{tier}]  first counterexample {claim.known_counterexample}")
            elif write_claim(claim, args.out):
                written += 1
            else:
                skipped += 1
    if not args.dry_run:
        print(f"Wrote {written} claims to {args.out} ({skipped} already existed)")


if __name__ == "__main__":
    main()
