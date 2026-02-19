#!/usr/bin/env python3
"""
Compare Nether Knight reliability across feature blocks.

Focus:
1) Between-session reliability (Session 1 vs Session 2; same rule type per person)
2) Split-half reliability (within Session 1)

Blocks:
- Delta RT only
- Timing only (Delta RT + cRT + iRT)
- Mediators only (c/i/d mediator components)
- Timing + full mediator set (c/i/d mediator components)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Session and split-half reliability comparison for NK feature blocks.")
    parser.add_argument(
        "--trial-features-csv",
        type=Path,
        default=PROJECT_ROOT / "manuscript-1-figures" / "NetherKnightMediators" / "trial_mediator_features.csv",
    )
    parser.add_argument(
        "--assoc-csv",
        type=Path,
        default=PROJECT_ROOT / "manuscript-1-figures" / "NetherKnightMediators" / "delta_rt_mediator_associations.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "manuscript-1-figures" / "NetherKnightMediators" / "ReliabilityComparison",
    )
    parser.add_argument("--top-k-mediators", type=int, default=7)
    parser.add_argument("--rule-type", type=str, default="Text", choices=["all", "Color", "Text"])
    parser.add_argument("--min-trials-per-condition", type=int, default=5)
    parser.add_argument("--min-people-per-iter", type=int, default=12)
    parser.add_argument("--max-rt", type=float, default=6.0)
    parser.add_argument("--between-bootstrap-iters", type=int, default=500)
    parser.add_argument("--split-half-iters", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def choose_top_mediators(assoc_csv: Path, top_k: int) -> List[str]:
    assoc = pd.read_csv(assoc_csv)
    assoc = assoc[assoc["mediator"].str.startswith("delta_")].copy()
    assoc = assoc[assoc["mediator"] != "delta_rt_sec"].copy()
    assoc = assoc.sort_values("pearson_p", na_position="last")
    return [m.replace("delta_", "", 1) for m in assoc["mediator"].head(top_k).tolist()]


def safe_corr(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 4:
        return np.nan
    xs = x[m]
    ys = y[m]
    if np.std(xs) < 1e-12 or np.std(ys) < 1e-12:
        return np.nan
    return float(np.corrcoef(xs, ys)[0, 1])


def standardized_pair(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    both = np.vstack([A, B])
    mu = np.mean(both, axis=0, keepdims=True)
    sd = np.std(both, axis=0, keepdims=True) + 1e-9
    return (A - mu) / sd, (B - mu) / sd


def pairwise_euclidean(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    diff = A[:, None, :] - B[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=2))


def icc_two_raters(x: np.ndarray) -> Tuple[float, float]:
    """
    Compute ICC(2,1) (absolute agreement) and ICC(3,1) (consistency)
    for an (n_targets x 2_raters) matrix.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != 2 or x.shape[0] < 2:
        return np.nan, np.nan
    if not np.isfinite(x).all():
        return np.nan, np.nan

    n, k = x.shape
    mean_row = np.mean(x, axis=1, keepdims=True)
    mean_col = np.mean(x, axis=0, keepdims=True)
    grand = float(np.mean(x))

    ss_row = float(k * np.sum((mean_row - grand) ** 2))
    ss_col = float(n * np.sum((mean_col - grand) ** 2))
    ss_tot = float(np.sum((x - grand) ** 2))
    ss_err = float(ss_tot - ss_row - ss_col)

    msr = ss_row / (n - 1) if n > 1 else np.nan
    msc = ss_col / (k - 1) if k > 1 else np.nan
    mse = ss_err / ((n - 1) * (k - 1)) if (n > 1 and k > 1) else np.nan
    if not np.isfinite(msr) or not np.isfinite(msc) or not np.isfinite(mse):
        return np.nan, np.nan

    den2 = msr + (k - 1) * mse + (k * (msc - mse) / n)
    den3 = msr + (k - 1) * mse
    icc2 = (msr - mse) / den2 if np.abs(den2) > 1e-12 else np.nan
    icc3 = (msr - mse) / den3 if np.abs(den3) > 1e-12 else np.nan
    return float(icc2), float(icc3)


def auroc_from_distance(D: np.ndarray) -> float:
    n = D.shape[0]
    if n < 2:
        return np.nan
    d_same = np.diag(D)
    d_diff = D[~np.eye(n, dtype=bool)]
    scores = np.r_[-d_same, -d_diff]
    labels = np.r_[np.ones(len(d_same), dtype=int), np.zeros(len(d_diff), dtype=int)]
    r = rankdata(scores)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    u = np.sum(r[labels == 1]) - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def block_metrics(A: np.ndarray, B: np.ndarray) -> Dict[str, float]:
    Az, Bz = standardized_pair(A, B)
    rs = np.array([safe_corr(Az[:, j], Bz[:, j]) for j in range(A.shape[1])], dtype=float)
    D = pairwise_euclidean(Az, Bz)
    n = D.shape[0]
    order = np.argsort(D, axis=1)
    top1 = float(np.mean(order[:, 0] == np.arange(n))) if n > 0 else np.nan
    rank_pct = np.empty(n, dtype=float)
    for i in range(n):
        rank = int(np.where(order[i] == i)[0][0]) + 1
        rank_pct[i] = rank / n
    return {
        "median_feature_r": float(np.nanmedian(rs)),
        "mean_feature_r": float(np.nanmean(rs)),
        "auroc": float(auroc_from_distance(D)),
        "top1": top1,
        "rank_pct_median": float(np.nanmedian(rank_pct)),
        "n_features": float(A.shape[1]),
        "n_people": float(A.shape[0]),
    }


def build_session_vector(gc: pd.DataFrame, gi: pd.DataFrame, mediators: Sequence[str]) -> np.ndarray:
    c_rt = float(gc["rt_sec"].mean())
    i_rt = float(gi["rt_sec"].mean())
    d_rt = i_rt - c_rt

    c_med = gc[list(mediators)].mean().to_numpy(float)
    i_med = gi[list(mediators)].mean().to_numpy(float)
    d_med = i_med - c_med
    return np.r_[d_rt, c_rt, i_rt, c_med, i_med, d_med]


def split_half_vector_pair(
    gc: pd.DataFrame,
    gi: pd.DataFrame,
    mediators: Sequence[str],
    rng: np.random.Generator,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if len(gc) < 4 or len(gi) < 4:
        return None
    idx_c = rng.permutation(len(gc))
    idx_i = rng.permutation(len(gi))
    cut_c = len(gc) // 2
    cut_i = len(gi) // 2
    if min(cut_c, len(gc) - cut_c, cut_i, len(gi) - cut_i) < 2:
        return None
    gc_a = gc.iloc[idx_c[:cut_c]]
    gc_b = gc.iloc[idx_c[cut_c:]]
    gi_a = gi.iloc[idx_i[:cut_i]]
    gi_b = gi.iloc[idx_i[cut_i:]]
    return (
        build_session_vector(gc_a, gi_a, mediators),
        build_session_vector(gc_b, gi_b, mediators),
    )


def _session_sort_key(ts_raw: object) -> Tuple[int, object]:
    if ts_raw is None:
        return (1, "")
    ts = pd.to_datetime(ts_raw, errors="coerce")
    if pd.isna(ts):
        return (1, str(ts_raw))
    return (0, ts)


def prepare_session_trials(
    trial_df: pd.DataFrame,
    mediators: Sequence[str],
    rule_type: str,
    min_trials_per_condition: int,
    max_rt: float,
) -> Tuple[Dict[str, List[Dict]], int]:
    df = trial_df.copy()
    if rule_type != "all":
        df = df[df["rule_type"] == rule_type].copy()
    df = df[df["condition"].isin(["Congruent", "Incongruent"])].copy()
    df["rt_sec"] = pd.to_numeric(df["rt_sec"], errors="coerce")
    df = df[np.isfinite(df["rt_sec"]) & (df["rt_sec"] > 0) & (df["rt_sec"] <= max_rt)].copy()
    for c in mediators:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["pid", "session_id", "condition", "rt_sec"] + list(mediators)).copy()

    by_pid: Dict[str, List[Dict]] = {}
    dropped_sessions = 0
    group_cols = ["pid", "session_id", "session_timestamp", "rule_type"]
    for keys, g in df.groupby(group_cols, as_index=False):
        pid, session_id, session_timestamp, rt = keys
        gc = g[g["condition"] == "Congruent"].copy()
        gi = g[g["condition"] == "Incongruent"].copy()
        if len(gc) < min_trials_per_condition or len(gi) < min_trials_per_condition:
            dropped_sessions += 1
            continue
        by_pid.setdefault(str(pid), []).append(
            {
                "pid": str(pid),
                "session_id": str(session_id),
                "session_timestamp": session_timestamp,
                "rule_type": rt,
                "gc": gc,
                "gi": gi,
            }
        )

    for pid in by_pid:
        by_pid[pid].sort(key=lambda r: _session_sort_key(r["session_timestamp"]))
    return by_pid, dropped_sessions


def evaluate_blocks(
    A: np.ndarray,
    B: np.ndarray,
    block_indices: Dict[str, np.ndarray],
    min_people_per_iter: int,
) -> List[Dict]:
    rows: List[Dict] = []
    for block, idx in block_indices.items():
        Ab = A[:, idx]
        Bb = B[:, idx]
        mask = np.isfinite(Ab).all(axis=1) & np.isfinite(Bb).all(axis=1)
        Ab = Ab[mask]
        Bb = Bb[mask]
        if Ab.shape[0] < min_people_per_iter:
            continue
        m = block_metrics(Ab, Bb)
        rows.append({"block": block, **m})
    return rows


def between_session_bootstrap(
    A: np.ndarray,
    B: np.ndarray,
    block_indices: Dict[str, np.ndarray],
    n_iters: int,
    min_people_per_iter: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: List[Dict] = []
    n = A.shape[0]
    if n < min_people_per_iter:
        return pd.DataFrame()
    for it in range(n_iters):
        idx = rng.integers(0, n, size=n)
        Ab = A[idx]
        Bb = B[idx]
        for r in evaluate_blocks(Ab, Bb, block_indices, min_people_per_iter):
            rows.append({"mode": "between_session", "iter": it, **r})
    return pd.DataFrame(rows)


def split_half_iterations(
    session1_trials: Dict[str, Dict],
    mediators: Sequence[str],
    block_indices: Dict[str, np.ndarray],
    n_iters: int,
    min_people_per_iter: int,
    rng: np.random.Generator,
) -> pd.DataFrame:
    rows: List[Dict] = []
    pids = sorted(session1_trials.keys())
    for it in range(n_iters):
        va: List[np.ndarray] = []
        vb: List[np.ndarray] = []
        for pid in pids:
            entry = session1_trials[pid]
            pair = split_half_vector_pair(entry["gc"], entry["gi"], mediators, rng)
            if pair is None:
                continue
            a, b = pair
            va.append(a)
            vb.append(b)
        if len(va) < min_people_per_iter:
            continue
        A = np.vstack(va)
        B = np.vstack(vb)
        for r in evaluate_blocks(A, B, block_indices, min_people_per_iter):
            rows.append({"mode": "split_half", "iter": it, **r})
    return pd.DataFrame(rows)


def summarise_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()
    rows = []
    for (mode, block), g in metrics_df.groupby(["mode", "block"]):
        rows.append(
            {
                "mode": mode,
                "block": block,
                "iters": int(g["iter"].nunique()),
                "median_feature_r_med": float(g["median_feature_r"].median()),
                "median_feature_r_iqr": float(g["median_feature_r"].quantile(0.75) - g["median_feature_r"].quantile(0.25)),
                "auroc_med": float(g["auroc"].median()),
                "auroc_iqr": float(g["auroc"].quantile(0.75) - g["auroc"].quantile(0.25)),
                "top1_med": float(g["top1"].median()),
                "rank_pct_med": float(g["rank_pct_median"].median()),
                "n_people_med": float(g["n_people"].median()),
            }
        )
    return pd.DataFrame(rows).sort_values(["mode", "block"]).reset_index(drop=True)


def compute_between_session_icc(
    A: np.ndarray,
    B: np.ndarray,
    feature_names: Sequence[str],
    block_indices: Dict[str, np.ndarray],
) -> pd.DataFrame:
    rows: List[Dict] = []
    for block, idx in block_indices.items():
        for j in idx:
            x = np.c_[A[:, j], B[:, j]]
            mask = np.isfinite(x).all(axis=1)
            x = x[mask]
            icc2, icc3 = icc_two_raters(x)
            rows.append(
                {
                    "block": block,
                    "feature_index": int(j),
                    "feature": feature_names[j],
                    "n_people": int(x.shape[0]),
                    "icc2_abs_agreement": icc2,
                    "icc3_consistency": icc3,
                }
            )
    return pd.DataFrame(rows)


def compute_split_half_icc(
    session1_trials: Dict[str, Dict],
    mediators: Sequence[str],
    feature_names: Sequence[str],
    block_indices: Dict[str, np.ndarray],
    n_iters: int,
    min_people_per_iter: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pids = sorted(session1_trials.keys())
    rows: List[Dict] = []
    for it in range(n_iters):
        va: List[np.ndarray] = []
        vb: List[np.ndarray] = []
        for pid in pids:
            entry = session1_trials[pid]
            pair = split_half_vector_pair(entry["gc"], entry["gi"], mediators, rng)
            if pair is None:
                continue
            a, b = pair
            va.append(a)
            vb.append(b)
        if len(va) < min_people_per_iter:
            continue

        A = np.vstack(va)
        B = np.vstack(vb)
        for block, idx in block_indices.items():
            for j in idx:
                x = np.c_[A[:, j], B[:, j]]
                mask = np.isfinite(x).all(axis=1)
                x = x[mask]
                if x.shape[0] < min_people_per_iter:
                    continue
                icc2, icc3 = icc_two_raters(x)
                rows.append(
                    {
                        "iter": int(it),
                        "block": block,
                        "feature_index": int(j),
                        "feature": feature_names[j],
                        "n_people": int(x.shape[0]),
                        "icc2_abs_agreement": icc2,
                        "icc3_consistency": icc3,
                    }
                )
    return pd.DataFrame(rows)


def summarise_icc_features(icc_df: pd.DataFrame) -> pd.DataFrame:
    if icc_df.empty:
        return icc_df.copy()
    grp = (
        icc_df.groupby(["block", "feature_index", "feature"], as_index=False)[
            ["icc2_abs_agreement", "icc3_consistency", "n_people"]
        ]
        .median()
        .rename(columns={"n_people": "n_people_median"})
    )
    return grp


def plot_icc_by_block(icc_df: pd.DataFrame, output_png: Path, title_prefix: str) -> None:
    block_order = ["delta_only", "timing_only", "mediators_only", "full"]
    title_map = {
        "delta_only": "ΔRT only",
        "timing_only": "Timing only (ΔRT+cRT+iRT)",
        "mediators_only": "Mediators only",
        "full": "Full (Timing + Mediators)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, block in zip(axes.ravel(), block_order):
        g = icc_df[icc_df["block"] == block].copy()
        if g.empty:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
            ax.set_title(title_map[block])
            continue

        g = g.sort_values("icc2_abs_agreement", ascending=False).reset_index(drop=True)
        x = np.arange(len(g), dtype=float)
        ax.plot(x, g["icc2_abs_agreement"].to_numpy(float), marker="o", linewidth=1.5, markersize=3, label="ICC(2,1)")
        ax.plot(x, g["icc3_consistency"].to_numpy(float), marker="o", linewidth=1.5, markersize=3, label="ICC(3,1)")
        ax.axhline(0.0, color="#4d4d4d", linestyle=":", linewidth=2.5, zorder=20)
        ax.axhline(0.5, color="#7f7f7f", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.axhline(0.75, color="#a0a0a0", linestyle="--", linewidth=1.0, alpha=0.7)
        ax.set_ylim(-0.4, 1.0)
        ax.set_title(title_map[block])
        ax.set_ylabel("ICC")
        ax.set_xlabel("Feature rank (sorted by ICC(2,1))")
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
        ax.set_xticks(x)
        ax.set_xticklabels(g["feature"].tolist(), rotation=70, ha="right", fontsize=7)
        if block == "delta_only":
            ax.legend(frameon=False, fontsize=8, loc="lower right")

    fig.suptitle(f"{title_prefix} ICC by Feature Block", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def plot_summary(metrics_df: pd.DataFrame, output_png: Path) -> None:
    block_order = [
        "delta_only",
        "timing_only",
        "mediators_only",
        "full",
    ]
    label_map = {
        "delta_only": "ΔRT",
        "timing_only": "Timing (ΔRT+cRT+iRT)",
        "mediators_only": "Mediators only",
        "full": "ΔRT+cRT+iRT+M",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax1, ax2, ax3, ax4 = axes.ravel()

    def _series(mode: str, metric: str) -> List[np.ndarray]:
        out = []
        for b in block_order:
            vals = metrics_df.loc[(metrics_df["mode"] == mode) & (metrics_df["block"] == b), metric].dropna()
            out.append(vals.to_numpy(float))
        return out

    if metrics_df.empty:
        for ax in axes.ravel():
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")
        fig.tight_layout()
        fig.savefig(output_png, dpi=300)
        fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
        plt.close(fig)
        return

    bs_r = _series("between_session", "median_feature_r")
    sh_r = _series("split_half", "median_feature_r")
    bs_a = _series("between_session", "auroc")
    sh_a = _series("split_half", "auroc")

    ax1.boxplot(bs_r, tick_labels=[label_map[b] for b in block_order], showfliers=False)
    ax1.axhline(0.0, color="#4d4d4d", linestyle=":", linewidth=3.0, zorder=20)
    ax1.set_title("Between-Session Reliability\nmedian feature r")
    ax1.set_ylabel("Median feature r (higher better)")

    ax2.boxplot(sh_r, tick_labels=[label_map[b] for b in block_order], showfliers=False)
    ax2.axhline(0.0, color="#4d4d4d", linestyle=":", linewidth=3.0, zorder=20)
    ax2.set_title("Split-Half Reliability\nmedian feature r")
    ax2.set_ylabel("Median feature r (higher better)")

    ax3.boxplot(bs_a, tick_labels=[label_map[b] for b in block_order], showfliers=False)
    ax3.axhline(0.5, color="#4d4d4d", linestyle=":", linewidth=3.0, zorder=20)
    ax3.set_title("Between-Session Identity Signal\nAUROC")
    ax3.set_ylabel("AUROC (chance=0.5)")

    ax4.boxplot(sh_a, tick_labels=[label_map[b] for b in block_order], showfliers=False)
    ax4.axhline(0.5, color="#4d4d4d", linestyle=":", linewidth=3.0, zorder=20)
    ax4.set_title("Split-Half Identity Signal\nAUROC")
    ax4.set_ylabel("AUROC (chance=0.5)")

    for ax in axes.ravel():
        ax.grid(axis="y", alpha=0.2, linewidth=0.5)
        ax.tick_params(axis="x", labelrotation=20)

    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mediators = choose_top_mediators(args.assoc_csv, args.top_k_mediators)
    trial_df = pd.read_csv(args.trial_features_csv)
    keep_cols = [
        "pid",
        "trial_id",
        "session_id",
        "session_timestamp",
        "rule_type",
        "condition",
        "rt_sec",
    ] + mediators
    missing = [c for c in keep_cols if c not in trial_df.columns]
    if missing:
        raise ValueError(f"Missing required columns in trial feature CSV: {missing}")
    trial_df = trial_df[keep_cols].copy()

    by_pid, dropped_sessions = prepare_session_trials(
        trial_df=trial_df,
        mediators=mediators,
        rule_type=args.rule_type,
        min_trials_per_condition=args.min_trials_per_condition,
        max_rt=args.max_rt,
    )

    pair_pids = [pid for pid, sessions in by_pid.items() if len(sessions) >= 2]
    if len(pair_pids) < args.min_people_per_iter:
        print("[WARN] Not enough participants with >=2 eligible sessions for reliability analysis.")
        print(f"[INFO] Found {len(pair_pids)} eligible participants; need at least {args.min_people_per_iter}.")
        return

    vec_s1: List[np.ndarray] = []
    vec_s2: List[np.ndarray] = []
    session1_trials: Dict[str, Dict] = {}
    for pid in pair_pids:
        s1, s2 = by_pid[pid][0], by_pid[pid][1]
        vec_s1.append(build_session_vector(s1["gc"], s1["gi"], mediators))
        vec_s2.append(build_session_vector(s2["gc"], s2["gi"], mediators))
        session1_trials[pid] = s1
    A = np.vstack(vec_s1)
    B = np.vstack(vec_s2)

    k = len(mediators)
    block_indices = {
        "delta_only": np.array([0], dtype=int),
        "timing_only": np.array([0, 1, 2], dtype=int),
        "mediators_only": np.arange(3, 3 + 3 * k, dtype=int),
        "full": np.arange(0, 3 + 3 * k, dtype=int),
    }

    rng = np.random.default_rng(args.seed)
    between_df = between_session_bootstrap(
        A=A,
        B=B,
        block_indices=block_indices,
        n_iters=args.between_bootstrap_iters,
        min_people_per_iter=args.min_people_per_iter,
        rng=rng,
    )
    split_df = split_half_iterations(
        session1_trials=session1_trials,
        mediators=mediators,
        block_indices=block_indices,
        n_iters=args.split_half_iters,
        min_people_per_iter=args.min_people_per_iter,
        rng=np.random.default_rng(args.seed + 1000),
    )
    metrics_df = pd.concat([between_df, split_df], ignore_index=True)
    if metrics_df.empty:
        print("[WARN] No successful reliability iterations.")
        return

    summary_df = summarise_metrics(metrics_df)
    fig_png = args.output_dir / "reliability_comparison_summary.png"
    metrics_csv = args.output_dir / "reliability_comparison_metrics.csv"
    summary_csv = args.output_dir / "reliability_comparison_block_summary.csv"
    summary_json = args.output_dir / "reliability_comparison_summary.json"

    metrics_df.to_csv(metrics_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)
    plot_summary(metrics_df, fig_png)

    feature_names = (
        ["delta_rt_sec", "rt_congruent_sec", "rt_incongruent_sec"]
        + [f"{m} [C]" for m in mediators]
        + [f"{m} [I]" for m in mediators]
        + [f"{m} [Δ]" for m in mediators]
    )
    icc_df_between = compute_between_session_icc(
        A=A,
        B=B,
        feature_names=feature_names,
        block_indices=block_indices,
    )
    icc_df_between["mode"] = "between_session"
    icc_df_split_raw = compute_split_half_icc(
        session1_trials=session1_trials,
        mediators=mediators,
        feature_names=feature_names,
        block_indices=block_indices,
        n_iters=args.split_half_iters,
        min_people_per_iter=args.min_people_per_iter,
        seed=args.seed + 2000,
    )
    icc_df_split_raw["mode"] = "split_half"
    icc_df_split = summarise_icc_features(icc_df_split_raw)
    icc_df_split["mode"] = "split_half"

    icc_csv = args.output_dir / "reliability_comparison_icc_by_feature.csv"
    icc_split_csv = args.output_dir / "reliability_comparison_splithalf_icc_by_feature.csv"
    icc_png = args.output_dir / "reliability_comparison_icc_by_block.png"
    icc_split_png = args.output_dir / "reliability_comparison_splithalf_icc_by_block.png"
    icc_df_between.to_csv(icc_csv, index=False)
    icc_df_split.to_csv(icc_split_csv, index=False)
    plot_icc_by_block(icc_df_between, icc_png, title_prefix="Between-Session")
    plot_icc_by_block(icc_df_split, icc_split_png, title_prefix="Split-Half")

    def _med(mode: str, block: str, col: str) -> float:
        x = metrics_df.loc[(metrics_df["mode"] == mode) & (metrics_df["block"] == block), col]
        return float(x.median()) if len(x) else float("nan")

    icc_summary_between = (
        icc_df_between.groupby("block", as_index=True)[["icc2_abs_agreement", "icc3_consistency"]]
        .median()
        .to_dict(orient="index")
        if not icc_df_between.empty
        else {}
    )
    icc_summary_split = (
        icc_df_split.groupby("block", as_index=True)[["icc2_abs_agreement", "icc3_consistency"]]
        .median()
        .to_dict(orient="index")
        if not icc_df_split.empty
        else {}
    )

    summary = {
        "analysis_rule_type": args.rule_type,
        "max_rt_sec": float(args.max_rt),
        "selected_mediators": mediators,
        "eligible_participants_with_two_sessions": int(len(pair_pids)),
        "dropped_sessions_for_trial_counts": int(dropped_sessions),
        "between_bootstrap_iters_completed": int(between_df["iter"].nunique()) if not between_df.empty else 0,
        "split_half_iters_completed": int(split_df["iter"].nunique()) if not split_df.empty else 0,
        "median_feature_r": {
            "between_session": {b: _med("between_session", b, "median_feature_r") for b in block_indices},
            "split_half": {b: _med("split_half", b, "median_feature_r") for b in block_indices},
        },
        "median_auroc": {
            "between_session": {b: _med("between_session", b, "auroc") for b in block_indices},
            "split_half": {b: _med("split_half", b, "auroc") for b in block_indices},
        },
        "incremental_feature_r": {
            "between_session_timing_minus_delta": _med("between_session", "timing_only", "median_feature_r")
            - _med("between_session", "delta_only", "median_feature_r"),
            "between_session_mediators_minus_timing": _med("between_session", "mediators_only", "median_feature_r")
            - _med("between_session", "timing_only", "median_feature_r"),
            "between_session_full_minus_mediators": _med("between_session", "full", "median_feature_r")
            - _med("between_session", "mediators_only", "median_feature_r"),
            "split_half_timing_minus_delta": _med("split_half", "timing_only", "median_feature_r")
            - _med("split_half", "delta_only", "median_feature_r"),
            "split_half_mediators_minus_timing": _med("split_half", "mediators_only", "median_feature_r")
            - _med("split_half", "timing_only", "median_feature_r"),
            "split_half_full_minus_mediators": _med("split_half", "full", "median_feature_r")
            - _med("split_half", "mediators_only", "median_feature_r"),
        },
        "between_session_icc_median_by_block": icc_summary_between,
        "split_half_icc_median_by_block": icc_summary_split,
    }
    with summary_json.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"[INFO] Rule scope: {args.rule_type}")
    print(f"[INFO] RT filter: 0 < rt_sec <= {args.max_rt}")
    print(f"[INFO] Selected mediators ({len(mediators)}): {mediators}")
    print(f"[INFO] Eligible participants (>=2 sessions): {len(pair_pids)}")
    print(f"[INFO] Between-session iterations: {summary['between_bootstrap_iters_completed']}/{args.between_bootstrap_iters}")
    print(f"[INFO] Split-half iterations: {summary['split_half_iters_completed']}/{args.split_half_iters}")
    print("[INFO] Median feature-r (between-session):")
    print(
        "  ΔRT={:.3f}, Timing(ΔRT+cRT+iRT)={:.3f}, Mediators={:.3f}, Full={:.3f}".format(
            summary["median_feature_r"]["between_session"]["delta_only"],
            summary["median_feature_r"]["between_session"]["timing_only"],
            summary["median_feature_r"]["between_session"]["mediators_only"],
            summary["median_feature_r"]["between_session"]["full"],
        )
    )
    print("[INFO] Median feature-r (split-half):")
    print(
        "  ΔRT={:.3f}, Timing(ΔRT+cRT+iRT)={:.3f}, Mediators={:.3f}, Full={:.3f}".format(
            summary["median_feature_r"]["split_half"]["delta_only"],
            summary["median_feature_r"]["split_half"]["timing_only"],
            summary["median_feature_r"]["split_half"]["mediators_only"],
            summary["median_feature_r"]["split_half"]["full"],
        )
    )
    print(f"[INFO] Wrote: {metrics_csv}")
    print(f"[INFO] Wrote: {summary_csv}")
    print(f"[INFO] Wrote: {fig_png}")
    print(f"[INFO] Wrote: {fig_png.with_suffix('.pdf')}")
    print(f"[INFO] Wrote: {icc_csv}")
    print(f"[INFO] Wrote: {icc_split_csv}")
    print(f"[INFO] Wrote: {icc_png}")
    print(f"[INFO] Wrote: {icc_png.with_suffix('.pdf')}")
    print(f"[INFO] Wrote: {icc_split_png}")
    print(f"[INFO] Wrote: {icc_split_png.with_suffix('.pdf')}")
    print(f"[INFO] Wrote: {summary_json}")


if __name__ == "__main__":
    main()
