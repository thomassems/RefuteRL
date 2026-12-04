"""Measure claim difficulty from eval results.

Difficulty depends on the model and budget, so each calibration file belongs
to one setup, for example calibration/deepseek-deepseek-flash-standard.json.
Claim files keep their DIFFICULTY as the tier the generator intended; the
calibration file records what was actually measured.

    uv run refuterl-eval --repeat 5
    uv run refuterl-calibrate results/<that run>.jsonl

Several results files from the same setup can be passed together, and their
attempts are pooled.
"""

import argparse
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_DIR = ROOT / "calibration"

EASY_MIN_RATE = 0.8
MEDIUM_MIN_RATE = 0.2
TIERS = ("easy", "medium", "hard")


def measured_tier(rate: float) -> str:
    if rate >= EASY_MIN_RATE:
        return "easy"
    if rate >= MEDIUM_MIN_RATE:
        return "medium"
    return "hard"


def run_name(provider: str, model: str, profile: str, tools_enabled: bool) -> str:
    """Shared name for results and calibration files of one setup."""
    model_slug = re.sub(r"[^A-Za-z0-9.-]+", "-", model)
    return f"{provider}-{model_slug}-{profile}" + ("" if tools_enabled else "-notools")


def calibrate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool result rows from one setup into per-claim solve rates."""
    setups = {(r["provider"], r["model"], r["profile"], r["tools_enabled"]) for r in rows}
    if len(setups) != 1:
        raise ValueError(f"results mix {len(setups)} setups; calibrate one at a time: {setups}")
    provider, model, profile, tools_enabled = setups.pop()

    per_claim: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"attempts": 0, "solves": 0, "errors": 0, "intended_tier": None}
    )
    for r in rows:
        entry = per_claim[r["claim_id"]]
        entry["intended_tier"] = r["difficulty"]
        if r["end_reason"] == "error":
            entry["errors"] += 1  # not the model's fault, so not an attempt
            continue
        entry["attempts"] += 1
        entry["solves"] += int(r["reward"] > 0)

    claims = {}
    for claim_id, entry in sorted(per_claim.items()):
        if entry["attempts"]:
            entry["rate"] = round(entry["solves"] / entry["attempts"], 3)
            entry["tier"] = measured_tier(entry["rate"])
        else:
            entry["rate"] = entry["tier"] = None
        claims[claim_id] = entry

    return {
        "provider": provider,
        "model": model,
        "profile": profile,
        "tools_enabled": tools_enabled,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "thresholds": {"easy": EASY_MIN_RATE, "medium": MEDIUM_MIN_RATE},
        "claims": claims,
    }


def load_calibration(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def summarize_by_measured_tier(results: list[Any], calibration: dict[str, Any]) -> str:
    """One line: this run's solves grouped by each claim's measured tier."""
    measured = {cid: c["tier"] for cid, c in calibration["claims"].items()}
    totals: dict[str, int] = defaultdict(int)
    wins: dict[str, int] = defaultdict(int)
    for r in results:
        if r.end_reason == "error":
            continue
        tier = measured.get(r.claim_id) or "uncalibrated"
        totals[tier] += 1
        wins[tier] += int(r.reward > 0)
    order = [t for t in (*TIERS, "uncalibrated") if t in totals]
    return "  by measured tier: " + ", ".join(f"{t} {wins[t]}/{totals[t]}" for t in order)


def compare_tiers(calibration: dict[str, Any]) -> str:
    """Table of intended tier (rows) against measured tier (columns)."""
    counts: dict[tuple[str, str], int] = defaultdict(int)
    for c in calibration["claims"].values():
        if c["tier"]:
            counts[(c["intended_tier"], c["tier"])] += 1
    lines = ["intended \\ measured   easy  medium  hard"]
    for intended in TIERS:
        row = [counts[(intended, m)] for m in TIERS]
        if any(row):
            lines.append(f"{intended:<20}" + "".join(f"{n:>6}" for n in row))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure claim difficulty from eval results.")
    parser.add_argument("results", type=Path, nargs="+", help="results .jsonl files, one setup")
    parser.add_argument("--out-dir", type=Path, default=CALIBRATION_DIR)
    args = parser.parse_args(argv)

    rows = [json.loads(line) for path in args.results for line in path.read_text().splitlines()]
    calibration = calibrate(rows)
    calibration["results_files"] = [p.name for p in args.results]

    name = run_name(
        calibration["provider"],
        calibration["model"],
        calibration["profile"],
        calibration["tools_enabled"],
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"{name}.json"
    out_path.write_text(json.dumps(calibration, indent=2) + "\n")

    claims = calibration["claims"]
    width = max(len(cid) for cid in claims)
    for cid, c in sorted(claims.items(), key=lambda kv: (kv[1]["rate"] is None, kv[1]["rate"])):
        rate = "n/a" if c["rate"] is None else f"{c['solves']}/{c['attempts']}"
        print(f"{cid:<{width}}  {rate:>5}  intended {c['intended_tier']:<6}  measured {c['tier']}")
    print()
    print(compare_tiers(calibration))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
