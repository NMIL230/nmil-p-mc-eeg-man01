#!/usr/bin/env python3
"""
Nether Knight session-level congruency delta scatter.

For each participant and rule type (Color/Text), this script:
1. Finds sessions with a single consistent Nether Knight rule type.
2. Computes session-level delta RT:
      delta = mean(RT_incongruent) - mean(RT_congruent)
3. Keeps only sessions with enough trials in both conditions.
4. Uses Session 1 vs Session 2 (chronological) for each PID+rule_type.
5. Plots Session1 delta vs Session2 delta as a scatter plot.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
from src.data_structures.game_data import GameDataManager  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Session1 vs Session2 Nether Knight ΔRT scatter by rule type.")
    parser.add_argument(
        "--manager-pkl",
        type=Path,
        default=PROJECT_ROOT / "data" / "structures" / "merged_structure.pkl",
        help="Path to merged GameDataManager pickle.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "manuscript-1-figures" / "NetherKnightCongruency",
        help="Output directory for plot and CSV tables.",
    )
    parser.add_argument(
        "--min-trials-per-condition",
        type=int,
        default=5,
        help="Minimum congruent and incongruent trial count required per session.",
    )
    parser.add_argument(
        "--max-rt",
        type=float,
        default=6.0,
        help="Maximum allowed RT (seconds) for trial inclusion.",
    )
    return parser.parse_args()


def _session_sort_key(session) -> Tuple[int, object]:
    ts = getattr(session, "timestamp", None)
    if ts is None:
        return (1, None)
    try:
        return (0, pd.to_datetime(ts))
    except Exception:
        return (0, str(ts))


def _get_rule_type(session) -> Optional[str]:
    rule_types = {
        t.additional_info.get("info", {}).get("rule_type")
        for t in session.trials
    }
    rule_types = {rt for rt in rule_types if rt is not None}
    if len(rule_types) == 1:
        return next(iter(rule_types))
    return None


def _session_delta_rt(session, min_trials_per_condition: int, max_rt: float) -> Optional[Dict[str, float]]:
    rt_cong: List[float] = []
    rt_incong: List[float] = []

    for trial in session.trials:
        rt = getattr(trial, "reaction_time", np.nan)
        if not np.isfinite(rt) or rt <= 0 or rt > max_rt:
            continue

        info = (trial.additional_info or {}).get("info", {})
        display = info.get("display", {}) if isinstance(info, dict) else {}
        text = display.get("text") if isinstance(display, dict) else None
        color = display.get("text_color") if isinstance(display, dict) else None
        if text is None or color is None:
            continue

        if text == color:
            rt_cong.append(float(rt))
        else:
            rt_incong.append(float(rt))

    if len(rt_cong) < min_trials_per_condition or len(rt_incong) < min_trials_per_condition:
        return None

    mean_cong = float(np.mean(rt_cong))
    mean_incong = float(np.mean(rt_incong))
    return {
        "n_congruent": len(rt_cong),
        "n_incongruent": len(rt_incong),
        "mean_rt_congruent": mean_cong,
        "mean_rt_incongruent": mean_incong,
        "delta_rt_incongruent_minus_congruent": mean_incong - mean_cong,
    }


def build_delta_pairs(manager: GameDataManager, min_trials_per_condition: int, max_rt: float) -> pd.DataFrame:
    rows: List[Dict] = []

    for pid, player in manager.players.items():
        game = player.games.get("NETHER_KNIGHT")
        if game is None:
            continue

        sessions_sorted = sorted(game.sessions.values(), key=_session_sort_key)
        by_rule: Dict[str, List[Dict]] = {}

        for session in sessions_sorted:
            rule_type = _get_rule_type(session)
            if rule_type is None:
                continue

            delta_info = _session_delta_rt(
                session=session,
                min_trials_per_condition=min_trials_per_condition,
                max_rt=max_rt,
            )
            if delta_info is None:
                continue

            by_rule.setdefault(rule_type, []).append(
                {
                    "pid": str(pid),
                    "rule_type": rule_type,
                    "session_id": session.session_id,
                    "session_timestamp": str(getattr(session, "timestamp", "")),
                    **delta_info,
                }
            )

        for rule_type, valid_sessions in by_rule.items():
            if len(valid_sessions) < 2:
                continue

            s1, s2 = valid_sessions[0], valid_sessions[1]
            rows.append(
                {
                    "pid": s1["pid"],
                    "rule_type": rule_type,
                    "session1_id": s1["session_id"],
                    "session1_timestamp": s1["session_timestamp"],
                    "session2_id": s2["session_id"],
                    "session2_timestamp": s2["session_timestamp"],
                    "session1_delta_rt": s1["delta_rt_incongruent_minus_congruent"],
                    "session2_delta_rt": s2["delta_rt_incongruent_minus_congruent"],
                    "session1_n_congruent": s1["n_congruent"],
                    "session1_n_incongruent": s1["n_incongruent"],
                    "session2_n_congruent": s2["n_congruent"],
                    "session2_n_incongruent": s2["n_incongruent"],
                }
            )

    return pd.DataFrame(rows)


def plot_delta_scatter(points_df: pd.DataFrame, output_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 7))

    color_map = {
        "Color": "#1f77b4",
        "Text": "#d62728",
    }

    for rule_type, group in points_df.groupby("rule_type"):
        ax.scatter(
            group["session1_delta_rt"],
            group["session2_delta_rt"],
            s=55,
            alpha=0.8,
            color=color_map.get(rule_type, "#444444"),
            edgecolors="white",
            linewidths=0.5,
            label=f"{rule_type} (n={len(group)})",
        )

    all_vals = np.concatenate(
        [points_df["session1_delta_rt"].to_numpy(), points_df["session2_delta_rt"].to_numpy()]
    )
    lim = float(np.nanmax(np.abs(all_vals))) if len(all_vals) else 1.0
    lim = max(lim, 0.2)
    pad = 0.1 * lim
    ax.set_xlim(-lim - pad, lim + pad)
    ax.set_ylim(-lim - pad, lim + pad)

    # Reference lines.
    ax.axline((0, 0), slope=1, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.axhline(0, color="0.5", linewidth=0.8, alpha=0.5)
    ax.axvline(0, color="0.5", linewidth=0.8, alpha=0.5)

    ax.set_xlabel("Session 1 ΔRT (Incongruent - Congruent), s")
    ax.set_ylabel("Session 2 ΔRT (Incongruent - Congruent), s")
    ax.set_title("Nether Knight Session Delta RT: Session 1 vs Session 2")
    ax.grid(alpha=0.2, linewidth=0.6)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manager = GameDataManager.load_from_pickle(args.manager_pkl)
    points_df = build_delta_pairs(
        manager=manager,
        min_trials_per_condition=args.min_trials_per_condition,
        max_rt=args.max_rt,
    )

    csv_path = args.output_dir / "NK_session_delta_scatter_points.csv"
    points_df.to_csv(csv_path, index=False)

    if points_df.empty:
        print("[WARN] No eligible PID+rule_type pairs found with at least 2 valid sessions.")
        print(f"[INFO] Wrote empty table: {csv_path}")
        return

    plot_path = args.output_dir / "NK_session_delta_scatter.png"
    plot_delta_scatter(points_df, plot_path)

    print(f"[INFO] Trial inclusion filter: 0 < RT <= {args.max_rt:.2f} sec")
    print(f"[INFO] Minimum trials per condition per session: {args.min_trials_per_condition}")
    print(f"[INFO] Eligible points (PID+rule_type): {len(points_df)}")
    print(f"[INFO] Unique participants: {points_df['pid'].nunique()}")
    print(f"[INFO] Rule types present: {sorted(points_df['rule_type'].unique().tolist())}")
    print(f"[INFO] Wrote: {csv_path}")
    print(f"[INFO] Wrote: {plot_path}")
    print(f"[INFO] Wrote: {plot_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
