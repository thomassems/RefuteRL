import json
from types import SimpleNamespace

import pytest

from refuterl.calibrate import (
    calibrate,
    compare_tiers,
    main,
    measured_tier,
    run_name,
    summarize_by_measured_tier,
)


def row(claim_id, reward, difficulty="hard", end_reason="submitted", **setup):
    return {
        "claim_id": claim_id,
        "reward": reward,
        "difficulty": difficulty,
        "end_reason": end_reason,
        "provider": setup.get("provider", "deepseek"),
        "model": setup.get("model", "deepseek-flash"),
        "profile": "standard",
        "tools_enabled": True,
    }


def test_tier_thresholds():
    assert measured_tier(1.0) == "easy"
    assert measured_tier(0.8) == "easy"
    assert measured_tier(0.6) == "medium"
    assert measured_tier(0.2) == "medium"
    assert measured_tier(0.0) == "hard"


def test_run_name():
    assert run_name("deepseek", "deepseek-flash", "standard", True) == (
        "deepseek-deepseek-flash-standard"
    )
    assert run_name("claude", "a/b c", "quick", False) == "claude-a-b-c-quick-notools"


def test_solve_rates_and_tiers():
    rows = (
        [row("always", 1.0, "hard")] * 5
        + [row("sometimes", 1.0, "easy")] * 2
        + [row("sometimes", 0.0, "easy")] * 3
        + [row("never", 0.0, "easy")] * 5
    )
    claims = calibrate(rows)["claims"]
    assert claims["always"] == {
        "attempts": 5, "solves": 5, "errors": 0, "intended_tier": "hard",
        "rate": 1.0, "tier": "easy",
    }  # fmt: skip
    assert (claims["sometimes"]["rate"], claims["sometimes"]["tier"]) == (0.4, "medium")
    assert (claims["never"]["rate"], claims["never"]["tier"]) == (0.0, "hard")


def test_errors_are_not_attempts():
    rows = [row("x", 1.0), row("x", 0.0, end_reason="error"), row("y", 0.0, end_reason="error")]
    claims = calibrate(rows)["claims"]
    assert (claims["x"]["attempts"], claims["x"]["errors"], claims["x"]["rate"]) == (1, 1, 1.0)
    assert claims["y"]["rate"] is None and claims["y"]["tier"] is None


def test_mixed_setups_are_refused():
    with pytest.raises(ValueError, match="mix"):
        calibrate([row("x", 1.0), row("x", 1.0, model="deepseek-v4-pro")])


def test_compare_tiers_table():
    rows = [row("a", 1.0, "hard")] * 5 + [row("b", 0.0, "hard")] * 5
    table = compare_tiers(calibrate(rows))
    assert table.splitlines()[1].split() == ["hard", "1", "0", "1"]


def test_summary_by_measured_tier():
    calibration = calibrate([row("a", 1.0)] * 5 + [row("b", 0.0)] * 5)
    results = [
        SimpleNamespace(claim_id="a", reward=1.0, end_reason="submitted"),
        SimpleNamespace(claim_id="b", reward=1.0, end_reason="submitted"),
        SimpleNamespace(claim_id="new", reward=0.0, end_reason="no_submit"),
    ]
    line = summarize_by_measured_tier(results, calibration)
    assert line == "  by measured tier: easy 1/1, hard 1/1, uncalibrated 0/1"


def test_command_writes_file(tmp_path, capsys):
    results = tmp_path / "run.jsonl"
    results.write_text("\n".join(json.dumps(r) for r in [row("a", 1.0)] * 3))
    main([str(results), "--out-dir", str(tmp_path / "cal")])
    written = json.loads((tmp_path / "cal" / "deepseek-deepseek-flash-standard.json").read_text())
    assert written["claims"]["a"]["tier"] == "easy"
    assert written["results_files"] == ["run.jsonl"]
    assert "intended" in capsys.readouterr().out
