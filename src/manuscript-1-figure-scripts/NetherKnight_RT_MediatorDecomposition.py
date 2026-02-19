#!/usr/bin/env python3
"""
Nether Knight RT mediator decomposition from RAW trajectories only.

Important:
- Uses ONLY raw trajectory channels: raw_x, raw_z, raw_yaw.
- Does NOT use standardized/flipped/mirrored channels for analysis.
- Any side-flipping should be display-only (not done here for inference).

Outputs:
1) trial_mediator_features.csv
2) participant_rule_condition_means.csv
3) participant_rule_deltas.csv  (Incongruent - Congruent)
4) delta_rt_mediator_associations.csv (all rule types)
5) delta_rt_mediator_associations_by_rule_type.csv
6) mediator_delta_scatter_grid.png/.pdf (5x2 aggregate panels, single RT-effect line each)
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
from src.data_structures.game_data import GameDataManager  # noqa: E402


HZ = 20.0
DT = 1.0 / HZ

# Detection thresholds (chosen to be conservative and robust).
MOVE_ONSET_SPEED = 0.12
HEADING_ONSET_RATE = np.deg2rad(12.0)
PAUSE_SPEED = 0.05
PAUSE_YAW_RATE = np.deg2rad(6.0)
SUSTAIN_SAMPLES = 3
PAUSE_MIN_SAMPLES = 3
COMMIT_X_THRESHOLD = 0.6
DWELL_X_THRESHOLD = 0.6
ARRIVAL_RADIUS = 0.2
FINAL_POS_WINDOW = 6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decompose NK RT into candidate behavioral mediators.")
    parser.add_argument(
        "--trajectory-pkl",
        type=Path,
        default=PROJECT_ROOT / "data" / "structures" / "processed_nether_knights.pkl",
        help="Path to processed trajectories (must include raw_x/raw_z/raw_yaw).",
    )
    parser.add_argument(
        "--manager-pkl",
        type=Path,
        default=PROJECT_ROOT / "data" / "structures" / "merged_structure.pkl",
        help="Path to merged GameDataManager pickle.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "manuscript-1-figures" / "NetherKnightMediators",
        help="Output directory for tables/plots.",
    )
    parser.add_argument(
        "--min-trials-per-condition",
        type=int,
        default=5,
        help="Minimum trials per condition for participant-level deltas.",
    )
    parser.add_argument(
        "--max-rt",
        type=float,
        default=10.0,
        help="Exclude trials with RT above this threshold (seconds).",
    )
    return parser.parse_args()


def _first_sustained(mask: np.ndarray, min_len: int) -> Optional[int]:
    run = 0
    for i, v in enumerate(mask):
        run = run + 1 if bool(v) else 0
        if run >= min_len:
            return i - min_len + 1
    return None


def _pause_stats(mask: np.ndarray, min_len: int) -> Tuple[int, int]:
    count = 0
    total = 0
    run = 0
    for v in mask:
        if bool(v):
            run += 1
        else:
            if run >= min_len:
                count += 1
                total += run
            run = 0
    if run >= min_len:
        count += 1
        total += run
    return count, total


def _metadata_from_manager(manager_pkl: Path) -> pd.DataFrame:
    manager = GameDataManager.load_from_pickle(manager_pkl)
    rows: List[Dict] = []
    for pid, player in manager.players.items():
        game = player.games.get("NETHER_KNIGHT")
        if game is None:
            continue
        for session_id, session in game.sessions.items():
            for trial_idx, trial in enumerate(session.trials):
                info = (trial.additional_info or {}).get("info", {})
                display = info.get("display", {}) if isinstance(info, dict) else {}
                text = display.get("text") if isinstance(display, dict) else None
                text_color = display.get("text_color") if isinstance(display, dict) else None
                if text is None or text_color is None:
                    continue
                rows.append(
                    {
                        "pid": str(pid),
                        "trial_id": f"{session_id}_trial{trial_idx}",
                        "session_id": session_id,
                        "session_timestamp": str(getattr(session, "timestamp", "")),
                        "rule_type": info.get("rule_type"),
                        "condition": "Congruent" if text == text_color else "Incongruent",
                        "accuracy": float(info.get("task_item_product", trial.success)),
                        "reaction_time": float(trial.reaction_time),
                    }
                )
    return pd.DataFrame(rows)


def _compute_trial_features(row: Dict, meta: Dict, max_rt: float) -> Optional[Dict]:
    rt = float(meta["reaction_time"])
    if (not np.isfinite(rt)) or rt <= 0 or rt > max_rt:
        return None

    x = np.asarray(row.get("raw_x"), dtype=float)
    z = np.asarray(row.get("raw_z"), dtype=float)
    yaw_deg = np.asarray(row.get("raw_yaw"), dtype=float)
    if x.size < 8 or z.size < 8 or yaw_deg.size < 8:
        return None

    n = int(min(x.size, z.size, yaw_deg.size))
    x = x[:n]
    z = z[:n]
    yaw_deg = yaw_deg[:n]

    valid = np.isfinite(x) & np.isfinite(z) & np.isfinite(yaw_deg)
    x = x[valid]
    z = z[valid]
    yaw_deg = yaw_deg[valid]
    if x.size < 8:
        return None

    # Keep analysis in raw channels, just zero-origin per trial for comparability.
    x = x - x[0]
    z = z - z[0]
    yaw = np.deg2rad(yaw_deg)
    yaw_unwrapped = np.unwrap(yaw)

    dx = np.diff(x)
    dz = np.diff(z)
    step_dist = np.hypot(dx, dz)
    speed = step_dist / DT
    yaw_rate = np.abs(np.diff(yaw_unwrapped)) / DT

    move_onset_interval = _first_sustained(speed > MOVE_ONSET_SPEED, SUSTAIN_SAMPLES)
    head_onset_interval = _first_sustained(yaw_rate > HEADING_ONSET_RATE, SUSTAIN_SAMPLES)

    move_onset_sec = np.nan if move_onset_interval is None else (move_onset_interval + 1) * DT
    head_onset_sec = np.nan if head_onset_interval is None else (head_onset_interval + 1) * DT

    move_series_start = 0 if move_onset_interval is None else move_onset_interval
    head_series_start = 0 if head_onset_interval is None else head_onset_interval

    move_pause_count, move_pause_intervals = _pause_stats(
        speed[move_series_start:] < PAUSE_SPEED,
        PAUSE_MIN_SAMPLES,
    )
    head_pause_count, head_pause_intervals = _pause_stats(
        yaw_rate[head_series_start:] < PAUSE_YAW_RATE,
        PAUSE_MIN_SAMPLES,
    )

    # Commitment to chosen side.
    end_x = float(x[-1])
    chosen_sign = np.sign(end_x)
    if chosen_sign == 0:
        chosen_sign = 1.0 if bool(row.get("right_sel", True)) else -1.0

    chosen_proj = x * chosen_sign
    commit_idx = _first_sustained(chosen_proj > COMMIT_X_THRESHOLD, SUSTAIN_SAMPLES)
    commitment_sec = np.nan if commit_idx is None else commit_idx * DT

    # Distractor side is opposite of chosen side if correct, else same as chosen side.
    correct = bool(meta["accuracy"] >= 0.5)
    distractor_sign = -chosen_sign if correct else chosen_sign
    target_sign = -distractor_sign

    distractor_proj = x * distractor_sign
    target_proj = x * target_sign
    x_step_toward = dx * target_sign

    distractor_mask = distractor_proj > DWELL_X_THRESHOLD
    target_mask = target_proj > DWELL_X_THRESHOLD

    distractor_entries = int(np.sum((~distractor_mask[:-1]) & distractor_mask[1:])) if distractor_mask.size > 1 else 0
    first_distractor_idx = np.where(distractor_mask)[0]
    first_target_idx = np.where(target_mask)[0]

    # Terminal hesitation: time after first stable arrival near final position.
    k = min(FINAL_POS_WINDOW, x.size)
    final_pos = np.array([np.median(x[-k:]), np.median(z[-k:])], dtype=float)
    dist_to_final = np.hypot(x - final_pos[0], z - final_pos[1])
    arrival_idx = _first_sustained(dist_to_final < ARRIVAL_RADIUS, SUSTAIN_SAMPLES)
    arrival_sec = np.nan if arrival_idx is None else arrival_idx * DT
    trace_duration = (x.size - 1) * DT
    terminal_hesitation_sec = np.nan if arrival_idx is None else max(0.0, trace_duration - arrival_idx * DT)

    last_move_intervals = np.where(speed > MOVE_ONSET_SPEED)[0]
    if last_move_intervals.size > 0:
        last_move_sample = int(last_move_intervals[-1] + 1)
        pre_action_idle_sec = max(0.0, trace_duration - last_move_sample * DT)
    else:
        pre_action_idle_sec = trace_duration

    path_length = float(np.sum(step_dist))
    straight_dist = float(np.hypot(x[-1] - x[0], z[-1] - z[0]))
    excess_path = path_length - straight_dist
    efficiency = np.nan if path_length <= 1e-9 else straight_dist / path_length
    tortuosity = np.nan if straight_dist <= 1e-9 else path_length / straight_dist
    total_heading_deviation_rad = float(np.sum(np.abs(np.diff(yaw_unwrapped))))
    net_progress_away_from_target = float(-np.sum(x_step_toward))

    out = {
        "pid": meta["pid"],
        "trial_id": meta["trial_id"],
        "session_id": meta["session_id"],
        "session_timestamp": meta["session_timestamp"],
        "rule_type": meta["rule_type"],
        "condition": meta["condition"],
        "accuracy": float(meta["accuracy"]),
        "rt_sec": rt,
        "trace_duration_sec": trace_duration,
        "n_samples": int(x.size),
        "movement_onset_sec": move_onset_sec,
        "heading_onset_sec": head_onset_sec,
        "heading_minus_movement_onset_sec": (
            np.nan if (not np.isfinite(move_onset_sec) or not np.isfinite(head_onset_sec))
            else head_onset_sec - move_onset_sec
        ),
        "commitment_onset_sec": commitment_sec,
        "movement_pause_count": int(move_pause_count),
        "movement_pause_time_sec": float(move_pause_intervals * DT),
        "heading_pause_count": int(head_pause_count),
        "heading_pause_time_sec": float(head_pause_intervals * DT),
        "path_length": path_length,
        "straight_line_distance": straight_dist,
        "excess_path_length": float(excess_path),
        "path_efficiency": efficiency,
        "tortuosity": tortuosity,
        "total_heading_deviation_rad": total_heading_deviation_rad,
        "net_progress_away_from_target": net_progress_away_from_target,
        "max_speed": float(np.nanmax(speed)) if speed.size else np.nan,
        "mean_speed_after_onset": (
            np.nan if move_onset_interval is None else float(np.nanmean(speed[move_onset_interval:]))
        ),
        "distractor_dwell_time_sec": float(np.sum(distractor_mask) * DT),
        "target_dwell_time_sec": float(np.sum(target_mask) * DT),
        "distractor_entry_count": distractor_entries,
        "first_distractor_time_sec": (
            np.nan if first_distractor_idx.size == 0 else float(first_distractor_idx[0] * DT)
        ),
        "first_target_time_sec": (
            np.nan if first_target_idx.size == 0 else float(first_target_idx[0] * DT)
        ),
        "max_distractor_excursion": float(np.nanmax(np.maximum(distractor_proj, 0.0))),
        "terminal_arrival_time_sec": arrival_sec,
        "terminal_hesitation_time_sec": terminal_hesitation_sec,
        "pre_action_idle_time_sec": pre_action_idle_sec,
    }
    return out


def _participant_deltas(trial_df: pd.DataFrame, min_trials_per_condition: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    agg_cols = [
        "rt_sec",
        "movement_onset_sec",
        "heading_onset_sec",
        "heading_minus_movement_onset_sec",
        "commitment_onset_sec",
        "movement_pause_count",
        "movement_pause_time_sec",
        "heading_pause_count",
        "heading_pause_time_sec",
        "path_length",
        "straight_line_distance",
        "excess_path_length",
        "path_efficiency",
        "tortuosity",
        "total_heading_deviation_rad",
        "net_progress_away_from_target",
        "distractor_dwell_time_sec",
        "target_dwell_time_sec",
        "distractor_entry_count",
        "first_distractor_time_sec",
        "first_target_time_sec",
        "max_distractor_excursion",
        "terminal_hesitation_time_sec",
        "pre_action_idle_time_sec",
    ]

    grouped = (
        trial_df.groupby(["pid", "rule_type", "condition"], as_index=False)
        .agg(
            n_trials=("trial_id", "count"),
            **{col: (col, "mean") for col in agg_cols},
        )
    )

    counts = grouped.pivot_table(
        index=["pid", "rule_type"],
        columns="condition",
        values="n_trials",
        fill_value=0,
    )
    keep_idx = counts[
        (counts.get("Congruent", 0) >= min_trials_per_condition)
        & (counts.get("Incongruent", 0) >= min_trials_per_condition)
    ].index
    grouped = grouped.set_index(["pid", "rule_type"]).loc[keep_idx].reset_index()

    wide = grouped.pivot_table(index=["pid", "rule_type"], columns="condition")
    wide.columns = [f"{m}_{c}" for m, c in wide.columns]
    wide = wide.reset_index()

    delta_rows = []
    for row in wide.to_dict(orient="records"):
        out = {"pid": row["pid"], "rule_type": row["rule_type"]}
        out["n_trials_congruent"] = row.get("n_trials_Congruent", np.nan)
        out["n_trials_incongruent"] = row.get("n_trials_Incongruent", np.nan)
        for col in agg_cols:
            ic = row.get(f"{col}_Incongruent", np.nan)
            cc = row.get(f"{col}_Congruent", np.nan)
            out[f"delta_{col}"] = float(ic - cc) if np.isfinite(ic) and np.isfinite(cc) else np.nan
        delta_rows.append(out)

    deltas = pd.DataFrame(delta_rows)
    return grouped, deltas


def _delta_associations(delta_df: pd.DataFrame, rule_type: Optional[str] = None) -> pd.DataFrame:
    if rule_type is not None:
        delta_df = delta_df[delta_df["rule_type"] == rule_type].copy()
    target = "delta_rt_sec"
    mediators = [c for c in delta_df.columns if c.startswith("delta_") and c != target]
    rows = []
    for m in mediators:
        sub = delta_df[[target, m]].dropna()
        if len(sub) < 4:
            rows.append(
                {
                    "mediator": m,
                    "n": len(sub),
                    "pearson_r": np.nan,
                    "pearson_p": np.nan,
                    "spearman_rho": np.nan,
                    "spearman_p": np.nan,
                }
            )
            continue
        pr, pp = stats.pearsonr(sub[target], sub[m])
        sr, sp = stats.spearmanr(sub[target], sub[m])
        rows.append(
            {
                "mediator": m,
                "n": len(sub),
                "pearson_r": float(pr),
                "pearson_p": float(pp),
                "spearman_rho": float(sr),
                "spearman_p": float(sp),
            }
        )
    out = pd.DataFrame(rows).sort_values("pearson_p", na_position="last")
    out.insert(0, "rule_type", "All" if rule_type is None else rule_type)
    return out


def _fit_line(ax, x: np.ndarray, y: np.ndarray, color: str, label: Optional[str] = None, linestyle: str = "-") -> None:
    if len(x) < 4:
        return
    if np.nanstd(x) < 1e-9:
        return
    lr = stats.linregress(x, y)
    x_line = np.array([np.nanmin(x), np.nanmax(x)], dtype=float)
    y_line = lr.intercept + lr.slope * x_line
    ax.plot(x_line, y_line, color=color, linewidth=1.6, alpha=0.9, linestyle=linestyle, label=label)


def _plot_delta_grid(delta_df: pd.DataFrame, output_png: Path) -> None:
    if delta_df.empty:
        return

    selected = [
        "delta_movement_onset_sec",
        "delta_heading_onset_sec",
        "delta_movement_pause_time_sec",
        "delta_heading_pause_time_sec",
        "delta_excess_path_length",
        "delta_distractor_dwell_time_sec",
        "delta_terminal_hesitation_time_sec",
        "delta_pre_action_idle_time_sec",
        "delta_net_progress_away_from_target",
        "delta_total_heading_deviation_rad",
    ]
    selected = [c for c in selected if c in delta_df.columns]
    if not selected:
        return

    ncols = 2
    nrows = 5
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.5 * nrows))
    axes = np.atleast_1d(axes).ravel()

    y = "delta_rt_sec"

    for i, med in enumerate(selected):
        ax = axes[i]
        sub = delta_df[[med, y]].dropna()
        ax.scatter(
            sub[med],
            sub[y],
            s=35,
            alpha=0.78,
            color="#1f1f1f",
        )
        _fit_line(
            ax,
            sub[med].to_numpy(float),
            sub[y].to_numpy(float),
            color="#1f77b4",
            label="RT-effect line" if i == 0 else None,
        )
        if len(sub) >= 4:
            r, p = stats.pearsonr(sub[med], sub[y])
            ax.set_title(f"{med.replace('delta_', '')}\nr={r:.2f}, p={p:.3g}", fontsize=10)
        else:
            ax.set_title(med.replace("delta_", ""), fontsize=10)
        ax.axhline(0, color="0.6", linewidth=0.8)
        ax.axvline(0, color="0.6", linewidth=0.8)
        ax.grid(alpha=0.2, linewidth=0.5)
        ax.set_xlabel("Incongruent - Congruent")
        ax.set_ylabel("ΔRT (s)")

    for j in range(len(selected), len(axes)):
        axes[j].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    if handles and labels:
        fig.legend(handles, labels, loc="upper right", frameon=False)
    fig.suptitle("Participant-Level ΔMediator vs ΔRT (Aggregate)", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    meta_df = _metadata_from_manager(args.manager_pkl)
    meta_map = {
        (r["pid"], r["trial_id"]): r
        for r in meta_df.to_dict(orient="records")
    }

    with args.trajectory_pkl.open("rb") as f:
        traj_rows = pickle.load(f)

    feature_rows: List[Dict] = []
    for row in traj_rows:
        key = (str(row.get("pid")), row.get("trial_id"))
        meta = meta_map.get(key)
        if meta is None:
            continue
        feats = _compute_trial_features(row=row, meta=meta, max_rt=args.max_rt)
        if feats is not None:
            feature_rows.append(feats)

    trial_df = pd.DataFrame(feature_rows)
    trial_csv = args.output_dir / "trial_mediator_features.csv"
    trial_df.to_csv(trial_csv, index=False)

    if trial_df.empty:
        print("[WARN] No valid trials after filtering.")
        print(f"[INFO] Wrote empty table: {trial_csv}")
        return

    means_df, delta_df = _participant_deltas(
        trial_df=trial_df,
        min_trials_per_condition=args.min_trials_per_condition,
    )
    means_csv = args.output_dir / "participant_rule_condition_means.csv"
    deltas_csv = args.output_dir / "participant_rule_deltas.csv"
    means_df.to_csv(means_csv, index=False)
    delta_df.to_csv(deltas_csv, index=False)

    assoc_df = _delta_associations(delta_df, rule_type=None)
    assoc_csv = args.output_dir / "delta_rt_mediator_associations.csv"
    assoc_df.to_csv(assoc_csv, index=False)

    by_rule_parts = []
    for rt in sorted(delta_df["rule_type"].dropna().unique().tolist()):
        by_rule_parts.append(_delta_associations(delta_df, rule_type=rt))
    assoc_by_rule = pd.concat(by_rule_parts, ignore_index=True) if by_rule_parts else pd.DataFrame()
    assoc_by_rule_csv = args.output_dir / "delta_rt_mediator_associations_by_rule_type.csv"
    assoc_by_rule.to_csv(assoc_by_rule_csv, index=False)

    plot_path = args.output_dir / "mediator_delta_scatter_grid.png"
    _plot_delta_grid(delta_df, plot_path)

    print(f"[INFO] Trials analyzed: {len(trial_df)}")
    print(
        f"[INFO] Participant-rule pairs with both conditions (>= {args.min_trials_per_condition} trials/condition): "
        f"{len(delta_df)}"
    )
    print(f"[INFO] Wrote: {trial_csv}")
    print(f"[INFO] Wrote: {means_csv}")
    print(f"[INFO] Wrote: {deltas_csv}")
    print(f"[INFO] Wrote: {assoc_csv}")
    print(f"[INFO] Wrote: {assoc_by_rule_csv}")
    print(f"[INFO] Wrote: {plot_path}")
    print(f"[INFO] Wrote: {plot_path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
