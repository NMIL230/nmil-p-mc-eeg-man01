#!/usr/bin/env python3
"""
Nether Knight congruency analysis (cohort-level first).

What this script does:
1. Loads one-sided Nether Knight trajectories from `processed_nether_knights.pkl`
   (uses mirrored coordinates/heading so left/right trials share one frame).
2. Joins trajectories to trial metadata in `merged_structure.pkl` to get:
   - congruency (display text == display text color)
   - reaction time
   - accuracy
3. Restricts to participants with both congruent and incongruent trials.
4. Computes cohort-level differences for:
   - response time
   - accuracy
   - path-shape metrics from resampled heading/position
5. Saves summary CSVs and a cohort figure.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy import stats

import sys


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(PROJECT_ROOT))
from src.data_structures.game_data import GameDataManager  # noqa: E402


CONGRUENT = "Congruent"
INCONGRUENT = "Incongruent"

# Match Fig11 trajectory spatial frame for direct comparability.
FIG11_XLIM = (-3.2, 3.2)
FIG11_YLIM = (0.0, 7.0)
TARGET_CENTER = (2.5, 6.0)
TARGET_BOX_SIZE = 0.717
DISTRACTOR_CENTER = (-TARGET_CENTER[0], TARGET_CENTER[1])
YAW_SHIFT = np.pi / 2
AVG_TRAJ_FILL_ALPHA = 0.2
AVG_TRAJ_ARROW_EVERY = 3
AVG_TRAJ_ARROW_LENGTH = 0.3
AVG_TRAJ_ARROW_HEAD_WIDTH = 0.1
AVG_TRAJ_ARROW_HEAD_LENGTH = 0.125
DOT_LINE_ALPHA = 0.09
DOT_POINT_ALPHA = 0.16
DOT_POINT_SIZE = 8
DOT_MEAN_LINE_ALPHA = 0.6
DOT_MEAN_POINT_ALPHA = 0.3
DOT_MEAN_POINT_SIZE = 14


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cohort-level Nether Knight congruency analysis.")
    parser.add_argument(
        "--trajectory-pkl",
        type=Path,
        default=PROJECT_ROOT / "data" / "structures" / "processed_nether_knights.pkl",
        help="Path to processed Nether Knight trajectories pickle.",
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
        default=PROJECT_ROOT / "manuscript-1-figures" / "NetherKnightCongruency",
        help="Directory for output plots/tables.",
    )
    parser.add_argument(
        "--resample-len",
        type=int,
        default=120,
        help="Number of samples per trajectory after temporal resampling.",
    )
    parser.add_argument(
        "--min-trials-per-condition",
        type=int,
        default=3,
        help="Minimum congruent and incongruent trajectory trials required per participant.",
    )
    return parser.parse_args()


def _resample_1d(values: np.ndarray, n: int) -> np.ndarray:
    if values.shape[0] == n:
        return values.astype(np.float32, copy=False)
    x_old = np.linspace(0.0, 1.0, num=values.shape[0], dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=n, dtype=np.float64)
    return np.interp(x_new, x_old, values).astype(np.float32)


def _trajectory_hits_box(x: np.ndarray, z: np.ndarray, center: Tuple[float, float], box_size: float) -> bool:
    half = box_size / 2.0
    cx, cz = center
    inside = (x >= (cx - half)) & (x <= (cx + half)) & (z >= (cz - half)) & (z <= (cz + half))
    return bool(np.any(inside))


def _extract_trial_metadata(manager_pkl: Path) -> pd.DataFrame:
    manager = GameDataManager.load_from_pickle(manager_pkl)
    rows: List[Dict] = []

    for pid, player in manager.players.items():
        game_data = player.games.get("NETHER_KNIGHT")
        if game_data is None:
            continue

        for session_id, session in game_data.sessions.items():
            for trial_idx, trial in enumerate(session.trials):
                info = (trial.additional_info or {}).get("info", {})
                display = info.get("display", {}) if isinstance(info, dict) else {}
                text_val = display.get("text") if isinstance(display, dict) else None
                color_val = display.get("text_color") if isinstance(display, dict) else None
                if text_val is None or color_val is None:
                    continue

                rows.append(
                    {
                        "pid": str(pid),
                        "trial_id": f"{session_id}_trial{trial_idx}",
                        "condition": CONGRUENT if text_val == color_val else INCONGRUENT,
                        "reaction_time": float(trial.reaction_time),
                        "accuracy": float(info.get("task_item_product", trial.success)),
                    }
                )

    return pd.DataFrame(rows)


def _compute_shape_metrics(x: np.ndarray, z: np.ndarray, heading: np.ndarray) -> Dict[str, float]:
    dx = np.diff(x)
    dz = np.diff(z)
    path_length = float(np.sum(np.hypot(dx, dz)))
    abs_x_auc = float(np.trapezoid(np.abs(x), dx=1.0 / max(1, (x.shape[0] - 1))))
    mean_heading = float(np.mean(heading))
    heading_var = float(np.var(heading))
    final_x = float(x[-1])
    final_z = float(z[-1])
    return {
        "path_length": path_length,
        "abs_x_auc": abs_x_auc,
        "mean_heading": mean_heading,
        "heading_var": heading_var,
        "final_x": final_x,
        "final_z": final_z,
    }


def _load_joined_trials(
    trajectory_pkl: Path,
    trial_meta: pd.DataFrame,
    resample_len: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    with trajectory_pkl.open("rb") as f:
        trajectory_rows = pickle.load(f)

    meta_lookup = {
        (row["pid"], row["trial_id"]): row
        for row in trial_meta.to_dict(orient="records")
    }

    metric_rows: List[Dict] = []
    traj_rows: List[Dict] = []

    for row in trajectory_rows:
        pid = str(row.get("pid"))
        trial_id = row.get("trial_id")
        if trial_id is None:
            continue

        meta = meta_lookup.get((pid, trial_id))
        if meta is None:
            continue

        x = np.asarray(row.get("mirrored_x"), dtype=np.float32)
        z = np.asarray(row.get("mirrored_z"), dtype=np.float32)
        h = np.asarray(row.get("mirrored_heading"), dtype=np.float32)
        yaw_deg = np.asarray(row.get("mirrored_yaw"), dtype=np.float32)
        if x.size < 2 or z.size < 2 or h.size < 2 or yaw_deg.size < 2:
            continue

        min_len = int(min(x.size, z.size, h.size, yaw_deg.size))
        x = x[:min_len]
        z = z[:min_len]
        h = h[:min_len]
        yaw_deg = yaw_deg[:min_len]

        if np.isnan(x).any() or np.isnan(z).any() or np.isnan(h).any() or np.isnan(yaw_deg).any():
            continue

        # Put all trials in a common origin; mirrored arrays already put them one-sided.
        x = x - x[0]
        z = z - z[0]
        yaw_rad = np.deg2rad(yaw_deg)
        h = h[:min_len]

        # Endpoint-aware outcome alignment:
        # enforce that trials ending in a correct hit are right-oriented,
        # and trials ending in an incorrect/mishit response are left-oriented.
        finite_x = x[np.isfinite(x)]
        if finite_x.size == 0:
            continue
        end_x = float(finite_x[-1])
        trial_is_correct = bool(meta["accuracy"] >= 0.5)
        should_flip = (trial_is_correct and end_x < 0.0) or ((not trial_is_correct) and end_x > 0.0)
        if should_flip:
            x = -x
            yaw_rad = -yaw_rad
            h = -h

        x_rs = _resample_1d(x, resample_len)
        z_rs = _resample_1d(z, resample_len)
        h_rs = _resample_1d(h, resample_len)
        yaw_rs = _resample_1d(yaw_rad, resample_len)
        hits_target = _trajectory_hits_box(x_rs, z_rs, TARGET_CENTER, TARGET_BOX_SIZE)
        hits_distractor = _trajectory_hits_box(x_rs, z_rs, DISTRACTOR_CENTER, TARGET_BOX_SIZE)

        metrics = _compute_shape_metrics(x_rs, z_rs, h_rs)
        metrics.update(
            {
                "pid": pid,
                "trial_id": trial_id,
                "condition": meta["condition"],
                "reaction_time": float(meta["reaction_time"]),
                "accuracy": float(meta["accuracy"]),
                "hits_target_box": float(hits_target),
                "hits_distractor_box": float(hits_distractor),
            }
        )
        metric_rows.append(metrics)
        traj_rows.append(
            {
                "pid": pid,
                "trial_id": trial_id,
                "condition": meta["condition"],
                "x_resampled": x_rs,
                "z_resampled": z_rs,
                "heading_resampled": h_rs,
                "yaw_resampled": yaw_rs,
                "hits_target_box": hits_target,
                "hits_distractor_box": hits_distractor,
            }
        )

    return pd.DataFrame(metric_rows), pd.DataFrame(traj_rows)


def _paired_test(df_wide: pd.DataFrame, metric: str) -> Dict[str, float]:
    c = df_wide[f"{metric}_{CONGRUENT}"].to_numpy(dtype=float)
    i = df_wide[f"{metric}_{INCONGRUENT}"].to_numpy(dtype=float)
    diff = i - c

    t_stat, t_p = stats.ttest_rel(i, c, nan_policy="omit")
    try:
        w_stat, w_p = stats.wilcoxon(diff)
    except ValueError:
        w_stat, w_p = np.nan, np.nan

    return {
        "metric": metric,
        "n": int(np.isfinite(diff).sum()),
        "mean_congruent": float(np.nanmean(c)),
        "mean_incongruent": float(np.nanmean(i)),
        "mean_diff_incongruent_minus_congruent": float(np.nanmean(diff)),
        "ttest_stat": float(t_stat),
        "ttest_p": float(t_p),
        "wilcoxon_stat": float(w_stat) if np.isfinite(w_stat) else np.nan,
        "wilcoxon_p": float(w_p) if np.isfinite(w_p) else np.nan,
    }


def _participant_condition_means(metric_df: pd.DataFrame) -> pd.DataFrame:
    agg = (
        metric_df.groupby(["pid", "condition"], as_index=False)
        .agg(
            n_trials=("trial_id", "count"),
            reaction_time=("reaction_time", "mean"),
            accuracy=("accuracy", "mean"),
            path_length=("path_length", "mean"),
            abs_x_auc=("abs_x_auc", "mean"),
            mean_heading=("mean_heading", "mean"),
            heading_var=("heading_var", "mean"),
            final_x=("final_x", "mean"),
            final_z=("final_z", "mean"),
        )
    )
    return agg


def _filter_both_conditions(
    metric_df: pd.DataFrame, traj_df: pd.DataFrame, min_trials_per_condition: int
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    counts = metric_df.groupby(["pid", "condition"]).size().unstack(fill_value=0)
    keep = counts[
        (counts.get(CONGRUENT, 0) >= min_trials_per_condition)
        & (counts.get(INCONGRUENT, 0) >= min_trials_per_condition)
    ].index.astype(str)
    keep_set = set(keep)

    metric_df = metric_df[metric_df["pid"].astype(str).isin(keep_set)].copy()
    traj_df = traj_df[traj_df["pid"].astype(str).isin(keep_set)].copy()
    return metric_df, traj_df, sorted(keep_set)


def _build_mean_trajectories(traj_df: pd.DataFrame) -> Dict[str, Dict[str, np.ndarray]]:
    by_pid_cond = []
    for (pid, condition), group in traj_df.groupby(["pid", "condition"]):
        x_stack = np.stack(group["x_resampled"].to_list(), axis=0)
        z_stack = np.stack(group["z_resampled"].to_list(), axis=0)
        h_stack = np.stack(group["heading_resampled"].to_list(), axis=0)
        yaw_stack = np.stack(group["yaw_resampled"].to_list(), axis=0)
        yaw_mean = np.arctan2(np.mean(np.sin(yaw_stack), axis=0), np.mean(np.cos(yaw_stack), axis=0))
        by_pid_cond.append(
            {
                "pid": pid,
                "condition": condition,
                "x_mean": x_stack.mean(axis=0),
                "z_mean": z_stack.mean(axis=0),
                "h_mean": h_stack.mean(axis=0),
                "yaw_mean": yaw_mean,
            }
        )

    out: Dict[str, Dict[str, np.ndarray]] = {}
    for condition in [CONGRUENT, INCONGRUENT]:
        cond_rows = [r for r in by_pid_cond if r["condition"] == condition]
        x = np.stack([r["x_mean"] for r in cond_rows], axis=0)
        z = np.stack([r["z_mean"] for r in cond_rows], axis=0)
        h = np.stack([r["h_mean"] for r in cond_rows], axis=0)
        yaw = np.stack([r["yaw_mean"] for r in cond_rows], axis=0)
        n = x.shape[0]
        if n > 1:
            x_sem = x.std(axis=0, ddof=1) / np.sqrt(n)
            h_sem = h.std(axis=0, ddof=1) / np.sqrt(n)
        else:
            x_sem = np.zeros_like(x.mean(axis=0))
            h_sem = np.zeros_like(h.mean(axis=0))
        out[condition] = {
            "x_stack": x,
            "z_stack": z,
            "h_stack": h,
            "yaw_stack": yaw,
            "x_mean": x.mean(axis=0),
            "z_mean": z.mean(axis=0),
            "h_mean": h.mean(axis=0),
            "yaw_mean": np.arctan2(np.mean(np.sin(yaw), axis=0), np.mean(np.cos(yaw), axis=0)),
            "x_sem": x_sem,
            "h_sem": h_sem,
        }
    return out


def _plot_cohort(
    participant_means: pd.DataFrame,
    trajectory_summary: Dict[str, Dict[str, np.ndarray]],
    traj_df: pd.DataFrame,
    output_path: Path,
) -> None:
    color_map = {CONGRUENT: "#2E7D32", INCONGRUENT: "#C62828"}

    fig, axes = plt.subplots(3, 2, figsize=(13, 14))
    ax_rt, ax_acc, ax_path_z, ax_heading_z, ax_path_t, ax_heading_t = axes.flatten()

    rt_cong = participant_means.loc[participant_means["condition"] == CONGRUENT, "reaction_time"].to_numpy()
    rt_incong = participant_means.loc[participant_means["condition"] == INCONGRUENT, "reaction_time"].to_numpy()
    rt_bins = np.histogram_bin_edges(np.concatenate([rt_cong, rt_incong]), bins=30)
    ax_rt.hist(rt_cong, bins=rt_bins, alpha=0.35, color=color_map[CONGRUENT], label=CONGRUENT, density=True)
    ax_rt.hist(rt_incong, bins=rt_bins, alpha=0.35, color=color_map[INCONGRUENT], label=INCONGRUENT, density=True)
    ax_rt.legend(frameon=False)
    ax_rt.set_xlabel("Reaction time (s)")
    ax_rt.set_ylabel("Density")
    ax_rt.set_title("Overlapping RT Distributions (Participant Means)")
    ax_rt.grid(alpha=0.2, linewidth=0.5)

    acc_cong = participant_means.loc[participant_means["condition"] == CONGRUENT, "accuracy"].to_numpy()
    acc_incong = participant_means.loc[participant_means["condition"] == INCONGRUENT, "accuracy"].to_numpy()
    acc_bins = np.histogram_bin_edges(np.concatenate([acc_cong, acc_incong]), bins=25)
    ax_acc.hist(acc_cong, bins=acc_bins, alpha=0.35, color=color_map[CONGRUENT], label=CONGRUENT, density=True)
    ax_acc.hist(acc_incong, bins=acc_bins, alpha=0.35, color=color_map[INCONGRUENT], label=INCONGRUENT, density=True)
    ax_acc.legend(frameon=False)
    ax_acc.set_xlabel("Accuracy")
    ax_acc.set_ylabel("Density")
    ax_acc.set_title("Overlapping Accuracy Distributions (Participant Means)")
    ax_acc.grid(alpha=0.2, linewidth=0.5)

    for cond in [CONGRUENT, INCONGRUENT]:
        x_stack = trajectory_summary[cond]["x_stack"]
        z_stack = trajectory_summary[cond]["z_stack"]
        for i in range(x_stack.shape[0]):
            ax_path_z.plot(
                x_stack[i],
                z_stack[i],
                color=color_map[cond],
                linewidth=0.8,
                alpha=0.12,
            )
        ax_path_z.plot(
            trajectory_summary[cond]["x_mean"],
            trajectory_summary[cond]["z_mean"],
            color=color_map[cond],
            linewidth=2.0,
            alpha=0.95,
            label=cond,
        )
    ax_path_z.scatter([0.0], [0.0], marker="o", color="black", s=30, zorder=5)
    square_bl = (
        TARGET_CENTER[0] - TARGET_BOX_SIZE / 2.0,
        TARGET_CENTER[1] - TARGET_BOX_SIZE / 2.0,
    )
    distractor_bl = (
        DISTRACTOR_CENTER[0] - TARGET_BOX_SIZE / 2.0,
        DISTRACTOR_CENTER[1] - TARGET_BOX_SIZE / 2.0,
    )
    ax_path_z.add_patch(
        patches.Rectangle(
            square_bl,
            TARGET_BOX_SIZE,
            TARGET_BOX_SIZE,
            facecolor="0.7",
            edgecolor="0.25",
            linewidth=1.0,
            alpha=0.75,
            zorder=2,
        )
    )
    ax_path_z.add_patch(
        patches.Rectangle(
            distractor_bl,
            TARGET_BOX_SIZE,
            TARGET_BOX_SIZE,
            facecolor="0.85",
            edgecolor="0.35",
            linewidth=1.0,
            alpha=0.75,
            zorder=2,
        )
    )
    ax_path_z.text(TARGET_CENTER[0], TARGET_CENTER[1] + 0.33, "Target", ha="center", va="bottom", fontsize=9)
    ax_path_z.text(DISTRACTOR_CENTER[0], DISTRACTOR_CENTER[1] + 0.33, "Distractor", ha="center", va="bottom", fontsize=9)
    ax_path_z.set_xlabel("Mirrored X (start-centered)")
    ax_path_z.set_ylabel("Mirrored Z (start-centered)")
    ax_path_z.set_title("Spaghetti Path Shapes + Cohort Means (X-Z)")
    ax_path_z.set_xlim(FIG11_XLIM)
    ax_path_z.set_ylim(FIG11_YLIM)
    ax_path_z.set_aspect("equal", adjustable="box")
    ax_path_z.legend(frameon=False)
    ax_path_z.grid(alpha=0.2, linewidth=0.5)

    for cond in [CONGRUENT, INCONGRUENT]:
        x_stack = trajectory_summary[cond]["x_stack"]
        z_stack = trajectory_summary[cond]["z_stack"]
        yaw_stack = trajectory_summary[cond]["yaw_stack"]

        x_avg = np.mean(x_stack, axis=0)
        z_avg = np.mean(z_stack, axis=0)
        x_25 = np.percentile(x_stack, 25, axis=0)
        x_75 = np.percentile(x_stack, 75, axis=0)
        polygon_x = np.concatenate([x_25, x_75[::-1]])
        polygon_z = np.concatenate([z_avg, z_avg[::-1]])
        ax_heading_z.fill(polygon_x, polygon_z, color=color_map[cond], alpha=AVG_TRAJ_FILL_ALPHA)
        ax_heading_z.plot(x_avg, z_avg, color=color_map[cond], linewidth=2.5, alpha=0.95, label=cond)

        yaw_avg = np.arctan2(np.mean(np.sin(yaw_stack), axis=0), np.mean(np.cos(yaw_stack), axis=0)) + YAW_SHIFT
        for t in range(0, yaw_avg.shape[0], AVG_TRAJ_ARROW_EVERY):
            dx = -AVG_TRAJ_ARROW_LENGTH * np.cos(yaw_avg[t])
            dz = AVG_TRAJ_ARROW_LENGTH * np.sin(yaw_avg[t])
            ax_heading_z.arrow(
                x_avg[t],
                z_avg[t],
                dx,
                dz,
                head_width=AVG_TRAJ_ARROW_HEAD_WIDTH,
                head_length=AVG_TRAJ_ARROW_HEAD_LENGTH,
                fc=color_map[cond],
                ec=color_map[cond],
                lw=1.0,
                length_includes_head=True,
            )

    ax_heading_z.scatter([0.0], [0.0], marker="o", color="black", s=30, zorder=5)
    ax_heading_z.add_patch(
        patches.Rectangle(
            square_bl,
            TARGET_BOX_SIZE,
            TARGET_BOX_SIZE,
            facecolor="0.7",
            edgecolor="0.25",
            linewidth=1.0,
            alpha=0.75,
            zorder=2,
        )
    )
    ax_heading_z.add_patch(
        patches.Rectangle(
            distractor_bl,
            TARGET_BOX_SIZE,
            TARGET_BOX_SIZE,
            facecolor="0.85",
            edgecolor="0.35",
            linewidth=1.0,
            alpha=0.75,
            zorder=2,
        )
    )
    ax_heading_z.text(TARGET_CENTER[0], TARGET_CENTER[1] + 0.33, "Target", ha="center", va="bottom", fontsize=9)
    ax_heading_z.text(DISTRACTOR_CENTER[0], DISTRACTOR_CENTER[1] + 0.33, "Distractor", ha="center", va="bottom", fontsize=9)
    ax_heading_z.set_xlabel("Mirrored X (start-centered)")
    ax_heading_z.set_ylabel("Mirrored Z (start-centered)")
    ax_heading_z.set_title("Average Trajectories + Heading Arrows (X-Z)")
    ax_heading_z.set_xlim(FIG11_XLIM)
    ax_heading_z.set_ylim(FIG11_YLIM)
    ax_heading_z.set_aspect("equal", adjustable="box")
    ax_heading_z.grid(alpha=0.2, linewidth=0.5)
    ax_heading_z.legend(frameon=False)

    # Bottom-left: same X-Z view, but time-indexed via dots (overlap -> darker lingering regions).
    for cond in [CONGRUENT, INCONGRUENT]:
        x_stack = trajectory_summary[cond]["x_stack"]
        z_stack = trajectory_summary[cond]["z_stack"]
        for i in range(x_stack.shape[0]):
            ax_path_t.plot(
                x_stack[i],
                z_stack[i],
                color=color_map[cond],
                linewidth=0.6,
                alpha=DOT_LINE_ALPHA,
            )
            ax_path_t.scatter(
                x_stack[i],
                z_stack[i],
                color=color_map[cond],
                s=DOT_POINT_SIZE,
                alpha=DOT_POINT_ALPHA,
                edgecolors="none",
            )
        ax_path_t.plot(
            trajectory_summary[cond]["x_mean"],
            trajectory_summary[cond]["z_mean"],
            color=color_map[cond],
            linewidth=1.6,
            alpha=DOT_MEAN_LINE_ALPHA,
            label=cond,
        )
        ax_path_t.scatter(
            trajectory_summary[cond]["x_mean"],
            trajectory_summary[cond]["z_mean"],
            color=color_map[cond],
            s=DOT_MEAN_POINT_SIZE,
            alpha=DOT_MEAN_POINT_ALPHA,
            edgecolors="none",
        )

    # Explicitly highlight trials that enter the mirrored distractor box.
    for cond in [CONGRUENT, INCONGRUENT]:
        cond_rows = traj_df[
            (traj_df["condition"] == cond) & (traj_df["hits_distractor_box"].astype(bool))
        ]
        for row in cond_rows.to_dict(orient="records"):
            x = row["x_resampled"]
            z = row["z_resampled"]
            ax_path_t.plot(x, z, color=color_map[cond], linewidth=1.0, alpha=0.35)
            ax_path_t.scatter(x, z, color=color_map[cond], s=DOT_POINT_SIZE + 2, alpha=0.22, edgecolors="none")
    ax_path_t.scatter([0.0], [0.0], marker="o", color="black", s=30, zorder=5)
    ax_path_t.add_patch(
        patches.Rectangle(
            square_bl,
            TARGET_BOX_SIZE,
            TARGET_BOX_SIZE,
            facecolor="0.7",
            edgecolor="0.25",
            linewidth=1.0,
            alpha=0.75,
            zorder=2,
        )
    )
    ax_path_t.add_patch(
        patches.Rectangle(
            distractor_bl,
            TARGET_BOX_SIZE,
            TARGET_BOX_SIZE,
            facecolor="0.85",
            edgecolor="0.35",
            linewidth=1.0,
            alpha=0.75,
            zorder=2,
        )
    )
    ax_path_t.text(TARGET_CENTER[0], TARGET_CENTER[1] + 0.33, "Target", ha="center", va="bottom", fontsize=9)
    ax_path_t.text(DISTRACTOR_CENTER[0], DISTRACTOR_CENTER[1] + 0.33, "Distractor", ha="center", va="bottom", fontsize=9)
    ax_path_t.set_xlabel("Mirrored X (start-centered)")
    ax_path_t.set_ylabel("Mirrored Z (start-centered)")
    ax_path_t.set_title("Time-Indexed Dot Paths + Means (X-Z)")
    ax_path_t.set_xlim(FIG11_XLIM)
    ax_path_t.set_ylim(FIG11_YLIM)
    ax_path_t.set_aspect("equal", adjustable="box")
    handles, labels = ax_path_t.get_legend_handles_labels()
    handles.extend(
        [
            Line2D([0], [0], color=color_map[CONGRUENT], lw=1.5, alpha=0.45, label=f"{CONGRUENT} distractor-hit"),
            Line2D([0], [0], color=color_map[INCONGRUENT], lw=1.5, alpha=0.45, label=f"{INCONGRUENT} distractor-hit"),
        ]
    )
    labels.extend([f"{CONGRUENT} distractor-hit", f"{INCONGRUENT} distractor-hit"])
    ax_path_t.legend(handles, labels, frameon=False)
    ax_path_t.grid(alpha=0.2, linewidth=0.5)

    # Bottom-right: arrow panel in X-Z using dot-interleaved average trajectories.
    for cond in [CONGRUENT, INCONGRUENT]:
        x_stack = trajectory_summary[cond]["x_stack"]
        z_stack = trajectory_summary[cond]["z_stack"]
        yaw_stack = trajectory_summary[cond]["yaw_stack"]
        x_avg = np.mean(x_stack, axis=0)
        z_avg = np.mean(z_stack, axis=0)

        ax_heading_t.plot(x_avg, z_avg, color=color_map[cond], linewidth=1.2, alpha=DOT_MEAN_LINE_ALPHA, label=cond)
        ax_heading_t.scatter(
            x_avg,
            z_avg,
            color=color_map[cond],
            s=DOT_MEAN_POINT_SIZE,
            alpha=DOT_MEAN_POINT_ALPHA,
            edgecolors="none",
        )

        yaw_avg = np.arctan2(np.mean(np.sin(yaw_stack), axis=0), np.mean(np.cos(yaw_stack), axis=0)) + YAW_SHIFT
        for t in range(0, yaw_avg.shape[0], AVG_TRAJ_ARROW_EVERY):
            dx = -AVG_TRAJ_ARROW_LENGTH * np.cos(yaw_avg[t])
            dz = AVG_TRAJ_ARROW_LENGTH * np.sin(yaw_avg[t])
            ax_heading_t.arrow(
                x_avg[t],
                z_avg[t],
                dx,
                dz,
                head_width=AVG_TRAJ_ARROW_HEAD_WIDTH,
                head_length=AVG_TRAJ_ARROW_HEAD_LENGTH,
                fc=color_map[cond],
                ec=color_map[cond],
                lw=1.0,
                length_includes_head=True,
            )

    ax_heading_t.scatter([0.0], [0.0], marker="o", color="black", s=30, zorder=5)
    ax_heading_t.add_patch(
        patches.Rectangle(
            square_bl,
            TARGET_BOX_SIZE,
            TARGET_BOX_SIZE,
            facecolor="0.7",
            edgecolor="0.25",
            linewidth=1.0,
            alpha=0.75,
            zorder=2,
        )
    )
    ax_heading_t.add_patch(
        patches.Rectangle(
            distractor_bl,
            TARGET_BOX_SIZE,
            TARGET_BOX_SIZE,
            facecolor="0.85",
            edgecolor="0.35",
            linewidth=1.0,
            alpha=0.75,
            zorder=2,
        )
    )
    ax_heading_t.text(TARGET_CENTER[0], TARGET_CENTER[1] + 0.33, "Target", ha="center", va="bottom", fontsize=9)
    ax_heading_t.text(DISTRACTOR_CENTER[0], DISTRACTOR_CENTER[1] + 0.33, "Distractor", ha="center", va="bottom", fontsize=9)
    ax_heading_t.set_xlabel("Mirrored X (start-centered)")
    ax_heading_t.set_ylabel("Mirrored Z (start-centered)")
    ax_heading_t.set_title("Time-Indexed Dot Means + Heading Arrows (X-Z)")
    ax_heading_t.set_xlim(FIG11_XLIM)
    ax_heading_t.set_ylim(FIG11_YLIM)
    ax_heading_t.set_aspect("equal", adjustable="box")
    ax_heading_t.grid(alpha=0.2, linewidth=0.5)
    ax_heading_t.legend(frameon=False)

    fig.suptitle("Nether Knight Cohort Congruency Analysis", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    fig.savefig(output_path.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trial_meta = _extract_trial_metadata(args.manager_pkl)
    metric_df, traj_df = _load_joined_trials(args.trajectory_pkl, trial_meta, args.resample_len)
    metric_df, traj_df, kept_pids = _filter_both_conditions(
        metric_df, traj_df, min_trials_per_condition=args.min_trials_per_condition
    )

    if metric_df.empty:
        raise RuntimeError("No eligible trials remained after filtering to participants with both conditions.")

    participant_means = _participant_condition_means(metric_df)
    participant_means.to_csv(args.output_dir / "participant_condition_means.csv", index=False)

    wide = participant_means.pivot(index="pid", columns="condition")
    wide.columns = [f"{metric}_{cond}" for metric, cond in wide.columns]
    wide = wide.reset_index()
    wide.to_csv(args.output_dir / "participant_condition_wide.csv", index=False)

    test_metrics = ["reaction_time", "accuracy", "path_length", "abs_x_auc", "mean_heading", "final_x", "final_z"]
    paired_results = pd.DataFrame([_paired_test(wide, m) for m in test_metrics])
    paired_results.to_csv(args.output_dir / "cohort_paired_stats.csv", index=False)

    trajectory_summary = _build_mean_trajectories(traj_df)
    _plot_cohort(participant_means, trajectory_summary, traj_df, args.output_dir / "cohort_congruency_overview.png")

    distractor_counts = (
        traj_df.groupby("condition")["hits_distractor_box"]
        .agg(["sum", "count"])
        .rename(columns={"sum": "distractor_hit_trials", "count": "total_trials"})
    )
    distractor_counts["distractor_hit_pct"] = (
        100.0 * distractor_counts["distractor_hit_trials"] / distractor_counts["total_trials"]
    )
    distractor_counts.to_csv(args.output_dir / "distractor_hit_summary.csv")

    print(f"[INFO] Eligible participants with both trial types: {len(kept_pids)}")
    print(f"[INFO] Eligible trajectories analyzed: {len(metric_df)}")
    print("[INFO] Wrote:")
    print(f"  - {args.output_dir / 'participant_condition_means.csv'}")
    print(f"  - {args.output_dir / 'participant_condition_wide.csv'}")
    print(f"  - {args.output_dir / 'cohort_paired_stats.csv'}")
    print(f"  - {args.output_dir / 'cohort_congruency_overview.png'}")
    print(f"  - {args.output_dir / 'cohort_congruency_overview.pdf'}")
    print(f"  - {args.output_dir / 'distractor_hit_summary.csv'}")
    print("[INFO] Cohort paired stats (Incongruent - Congruent):")
    print(
        paired_results[
            [
                "metric",
                "n",
                "mean_congruent",
                "mean_incongruent",
                "mean_diff_incongruent_minus_congruent",
                "ttest_p",
                "wilcoxon_p",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
