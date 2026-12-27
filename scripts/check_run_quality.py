#!/usr/bin/env python3
"""Single-line run quality check for Carnage-512 train.log."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Optional


def _last_float(pattern: str, text: str) -> Optional[float]:
    matches = re.findall(pattern, text)
    if not matches:
        return None
    return float(matches[-1].replace(",", ""))


def analyze_log(text: str) -> tuple[str, list[str], dict[str, Optional[float]]]:
    steps = _last_float(r"Total Timesteps:\s*([\d,]+)", text)
    iters = _last_float(r"Total Iterations:\s*([\d,]+)", text)
    avg_rew = _last_float(r"Average Step Reward:\s*([-+eE0-9.]+)", text)
    entropy = _last_float(r"Policy Entropy:\s*([-+eE0-9.]+)", text)
    kl = _last_float(r"Mean KL Divergence:\s*([-+eE0-9.]+)", text)
    pol_upd = _last_float(r"Policy Update Magnitude:\s*([-+eE0-9.]+)", text)
    crit_upd = _last_float(r"Critic Update Magnitude:\s*([-+eE0-9.]+)", text)
    sps = _last_float(r"Overall Steps/Second:\s*([\d.,]+)", text)
    col_sps = _last_float(r"Collection Steps/Second:\s*([\d.,]+)", text)
    con_sps = _last_float(r"Consumption Steps/Second:\s*([\d.,]+)", text)
    goal_fire = _last_float(r"GoalAndConcede/(?:Blue|Orange).*?fire=([0-9.]+)%", text)
    ent_scale = _last_float(r"EntropyCtrl \|.*?entropyScale=([0-9.eE+-]+)", text)

    nexto_scores = re.findall(r"\[TieredELO\] Nexto\(\d+\):[A-Z]+\((\d+)W-(\d+)D-(\d+)L (\d+):(\d+)\)", text)
    phases_seen = re.findall(r"Phase (1\.5|1|2|3|4) \(([^)]+)\)", text)
    saw_warmup = any(p in ("1", "1.5") and ("Touch" in name or "Score" in name) for p, name in phases_seen)
    in_phase2_plus = any(p in ("2", "3", "4") for p, _ in phases_seen) or (steps is not None and steps >= 100_000_000)

    score = 100
    issues: list[str] = []

    if in_phase2_plus and not saw_warmup and phases_seen:
        score -= 35
        issues.append("skipped P1/P1.5 warmup")

    if goal_fire is not None:
        if goal_fire < 0.05:
            score -= 35
            issues.append(f"sparse goals ({goal_fire:.4f}%)")
        elif goal_fire < 0.10:
            score -= 15
            issues.append(f"low goals ({goal_fire:.4f}%)")

    if kl is not None:
        if kl < 5e-5:
            score -= 20
            issues.append(f"KL near zero ({kl:.2e})")
        elif kl > 2e-2:
            score -= 25
            issues.append(f"KL spike ({kl:.2e})")
        elif kl > 1.2e-2:
            score -= 10
            issues.append(f"KL high ({kl:.2e})")

    if crit_upd is not None:
        if crit_upd < 0.008:
            score -= 20
            issues.append(f"critic flat ({crit_upd:.4f})")
        elif crit_upd < 0.015:
            score -= 8
            issues.append(f"critic weak ({crit_upd:.4f})")

    if entropy is not None:
        if entropy < 0.08:
            score -= 20
            issues.append(f"entropy collapsed ({entropy:.3f})")
        elif entropy > 0.65 and ent_scale is not None and ent_scale <= 0.0011:
            score -= 15
            issues.append(f"entropy pinned above cap ({entropy:.3f} @ scale={ent_scale})")

    if nexto_scores:
        w, d, l, gf, ga = map(int, nexto_scores[-1])
        if len(nexto_scores) >= 2:
            pw, pd, pl, pgf, pga = map(int, nexto_scores[0])
            cur_share = gf / max(1, gf + ga)
            prev_share = pgf / max(1, pgf + pga)
            if gf == 0 and ga >= 500:
                score -= 25
                issues.append(f"Nexto 0 goals ({gf}:{ga})")
            elif cur_share < prev_share * 0.7 and gf < 10:
                score -= 15
                issues.append(f"Nexto regressing ({pgf}:{pga} -> {gf}:{ga})")
        elif gf == 0 and ga >= 500:
            score -= 25
            issues.append(f"Nexto 0 goals ({gf}:{ga})")

    if sps is not None and sps < 150_000:
        score -= 10
        issues.append(f"low SPS ({sps:,.0f})")

    score = max(0, min(100, score))
    if score >= 80:
        verdict = "GOOD"
    elif score >= 60:
        verdict = "WATCH"
    elif score >= 35:
        verdict = "STALLED"
    else:
        verdict = "TRASH"

    metrics = {
        "steps": steps,
        "iters": iters,
        "avg_rew": avg_rew,
        "entropy": entropy,
        "kl": kl,
        "pol_upd": pol_upd,
        "crit_upd": crit_upd,
        "sps": sps,
        "col_sps": col_sps,
        "con_sps": con_sps,
        "goal_fire": goal_fire,
        "nexto_gf": float(nexto_scores[-1][3]) if nexto_scores else None,
        "nexto_ga": float(nexto_scores[-1][4]) if nexto_scores else None,
    }
    return f"{verdict} ({score}/100)", issues, metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Score Carnage-512 train.log run quality.")
    parser.add_argument("log_path", nargs="?", default="/kaggle/working/train.log", help="Path to train.log")
    args = parser.parse_args()

    path = Path(args.log_path)
    if not path.is_file():
        print(f"[ERROR] Log not found: {path}", file=sys.stderr)
        return 1

    text = path.read_text(encoding="utf-8", errors="replace")
    rating, issues, m = analyze_log(text)
    steps_s = f"{m['steps']:,.0f}" if m["steps"] is not None else "?"
    sps_s = f"{m['sps']:,.0f}" if m["sps"] is not None else "?"
    kl_s = f"{m['kl']:.2e}" if m["kl"] is not None else "?"
    ent_s = f"{m['entropy']:.3f}" if m["entropy"] is not None else "?"
    crit_s = f"{m['crit_upd']:.4f}" if m["crit_upd"] is not None else "?"
    gf_s = f"{m['goal_fire']:.4f}%" if m["goal_fire"] is not None else "?"
    nx_s = f"{int(m['nexto_gf'])}:{int(m['nexto_ga'])}" if m["nexto_gf"] is not None else "n/a"

    print(
        f"RUN_QUALITY: {rating} | steps={steps_s} | sps={sps_s} | "
        f"ent={ent_s} | kl={kl_s} | crit={crit_s} | goal_fire={gf_s} | nexto={nx_s}"
    )
    if issues:
        print("ISSUES: " + "; ".join(issues))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
