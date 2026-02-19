#!/usr/bin/env python3
"""
Assess progressive person-level identity signal across nested feature blocks:
1) Delta RT only
2) Delta RT + cRT + iRT
3) Delta RT + cRT + iRT + mediator deltas

Primary metrics are rank/probability/separability, not Top-K alone.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import rankdata


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Progressive identity-signal analysis for Nether Knight.")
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
        default=PROJECT_ROOT / "manuscript-1-figures" / "NetherKnightMediators" / "IdentityProgression",
    )
    parser.add_argument("--top-k-mediators", type=int, default=7)
    parser.add_argument("--split-half-iters", type=int, default=300)
    parser.add_argument("--reliability-iters", type=int, default=300)
    parser.add_argument("--min-trials-per-condition", type=int, default=5)
    parser.add_argument("--min-people-per-iter", type=int, default=12)
    parser.add_argument("--rule-type", type=str, default="Text", choices=["all", "Color", "Text"])
    parser.add_argument(
        "--first-session-only",
        dest="first_session_only",
        action="store_true",
        help="Restrict to each participant's first eligible session (default).",
    )
    parser.add_argument(
        "--all-sessions",
        dest="first_session_only",
        action="store_false",
        help="Use all eligible sessions instead of first-session-only.",
    )
    parser.set_defaults(first_session_only=True)
    parser.add_argument("--shrinkage", type=float, default=0.2, help="Covariance shrinkage toward diagonal [0,1].")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def choose_top_mediators(assoc_csv: Path, top_k: int) -> List[str]:
    assoc = pd.read_csv(assoc_csv)
    assoc = assoc[assoc["mediator"].str.startswith("delta_")].copy()
    assoc = assoc[assoc["mediator"] != "delta_rt_sec"].copy()
    assoc = assoc.sort_values("pearson_p", na_position="last")
    return [m.replace("delta_", "", 1) for m in assoc["mediator"].head(top_k).tolist()]


def filter_scope_trials(
    trial_df: pd.DataFrame,
    rule_type: str,
    first_session_only: bool,
    min_trials_per_condition: int,
) -> pd.DataFrame:
    df = trial_df.copy()
    if rule_type != "all":
        df = df[df["rule_type"] == rule_type].copy()

    counts = (
        df.groupby(["pid", "session_id", "session_timestamp", "rule_type", "condition"], as_index=False)["trial_id"]
        .count()
        .rename(columns={"trial_id": "n_trials"})
    )
    wide = counts.pivot_table(
        index=["pid", "session_id", "session_timestamp", "rule_type"],
        columns="condition",
        values="n_trials",
        fill_value=0,
    ).reset_index()
    wide = wide[
        (wide.get("Congruent", 0) >= min_trials_per_condition)
        & (wide.get("Incongruent", 0) >= min_trials_per_condition)
    ].copy()
    if wide.empty:
        return df.iloc[0:0].copy()

    if first_session_only:
        wide["session_timestamp"] = pd.to_datetime(wide["session_timestamp"], errors="coerce")
        wide = wide.sort_values("session_timestamp").groupby("pid", as_index=False).first()

    keep = wide[["pid", "session_id", "rule_type"]].drop_duplicates()
    return df.merge(keep, on=["pid", "session_id", "rule_type"], how="inner")


def split_half_person_features(
    df_person: pd.DataFrame,
    mediators: List[str],
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray] | None:
    gc = df_person[df_person["condition"] == "Congruent"].reset_index(drop=True)
    gi = df_person[df_person["condition"] == "Incongruent"].reset_index(drop=True)
    if len(gc) < 4 or len(gi) < 4:
        return None

    idx_c = rng.permutation(len(gc))
    idx_i = rng.permutation(len(gi))
    cut_c = len(gc) // 2
    cut_i = len(gi) // 2
    if min(cut_c, len(gc) - cut_c, cut_i, len(gi) - cut_i) < 2:
        return None

    gc_a, gc_b = gc.iloc[idx_c[:cut_c]], gc.iloc[idx_c[cut_c:]]
    gi_a, gi_b = gi.iloc[idx_i[:cut_i]], gi.iloc[idx_i[cut_i:]]

    def pack(gcc: pd.DataFrame, gii: pd.DataFrame) -> np.ndarray:
        c_rt = float(gcc["rt_sec"].mean())
        i_rt = float(gii["rt_sec"].mean())
        d_rt = i_rt - c_rt
        c_med = gcc[mediators].mean().to_numpy(float)
        i_med = gii[mediators].mean().to_numpy(float)
        d_med = i_med - c_med
        # Layout: [d_rt, c_rt, i_rt, mediator_C..., mediator_I..., mediator_D...]
        return np.r_[d_rt, c_rt, i_rt, c_med, i_med, d_med]

    return pack(gc_a, gi_a), pack(gc_b, gi_b)


def build_iteration_dataset(
    trial_df: pd.DataFrame,
    mediators: List[str],
    min_people_per_iter: int,
    rng: np.random.Generator,
) -> Dict[str, np.ndarray] | None:
    rows = []
    for pid, dfp in trial_df.groupby("pid"):
        pair = split_half_person_features(dfp, mediators, rng)
        if pair is None:
            continue
        a, b = pair
        rows.append((str(pid), a, b))
    if len(rows) < min_people_per_iter:
        return None

    pids = np.array([r[0] for r in rows], dtype=object)
    A = np.vstack([r[1] for r in rows])
    B = np.vstack([r[2] for r in rows])
    return {"pids": pids, "A": A, "B": B}


def _safe_corr(x: np.ndarray, y: np.ndarray) -> float:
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


def estimate_mediator_reliability(
    trial_df: pd.DataFrame,
    mediators: List[str],
    n_iters: int,
    min_people_per_iter: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows: List[Dict] = []
    k = len(mediators)
    for it in range(n_iters):
        data = build_iteration_dataset(trial_df, mediators, min_people_per_iter, rng)
        if data is None:
            continue
        A = data["A"]
        B = data["B"]
        for j, m in enumerate(mediators):
            r_c = _safe_corr(A[:, 3 + j], B[:, 3 + j])
            r_i = _safe_corr(A[:, 3 + k + j], B[:, 3 + k + j])
            r_d = _safe_corr(A[:, 3 + 2 * k + j], B[:, 3 + 2 * k + j])
            rows.append({"iter": it, "mediator": m, "component": "congruent", "split_half_r": r_c})
            rows.append({"iter": it, "mediator": m, "component": "incongruent", "split_half_r": r_i})
            rows.append({"iter": it, "mediator": m, "component": "delta", "split_half_r": r_d})
    rel = pd.DataFrame(rows)
    if rel.empty:
        return pd.DataFrame(columns=["mediator", "component", "median_r", "weight"])
    out = (
        rel.groupby(["mediator", "component"], as_index=False)["split_half_r"]
        .median()
        .rename(columns={"split_half_r": "median_r"})
    )
    out["weight"] = out["median_r"].clip(lower=0.0, upper=1.0)
    return out.sort_values(["component", "weight"], ascending=[True, False]).reset_index(drop=True)


def zscore_train_test(A: np.ndarray, B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    both = np.vstack([A, B])
    mu = np.mean(both, axis=0, keepdims=True)
    sd = np.std(both, axis=0, keepdims=True) + 1e-9
    return (A - mu) / sd, (B - mu) / sd


def shrink_cov_inv(X: np.ndarray, shrinkage: float) -> np.ndarray:
    cov = np.cov(X, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]], dtype=float)
    diag = np.diag(np.diag(cov))
    s = float(np.clip(shrinkage, 0.0, 1.0))
    cov_s = (1.0 - s) * cov + s * diag
    cov_s = cov_s + np.eye(cov_s.shape[0]) * 1e-6
    return np.linalg.pinv(cov_s)


def pairwise_mahalanobis(A: np.ndarray, B: np.ndarray, VI: np.ndarray) -> np.ndarray:
    n = A.shape[0]
    d = np.empty((n, n), dtype=float)
    for i in range(n):
        diff = B - A[i]
        d[i] = np.sqrt(np.einsum("ij,jk,ik->i", diff, VI, diff))
    return d


def auroc_from_dist(d_same: np.ndarray, d_diff: np.ndarray) -> float:
    scores = np.r_[-d_same, -d_diff]
    labels = np.r_[np.ones(len(d_same), dtype=int), np.zeros(len(d_diff), dtype=int)]
    r = rankdata(scores)
    n_pos = int(labels.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return np.nan
    u = np.sum(r[labels == 1]) - n_pos * (n_pos + 1) / 2
    return float(u / (n_pos * n_neg))


def identity_metrics_from_distance(D: np.ndarray) -> Dict[str, float | np.ndarray]:
    n = D.shape[0]
    true = np.diag(D)
    diff = D[~np.eye(n, dtype=bool)]
    auroc = auroc_from_dist(true, diff)

    true_ranks = np.empty(n, dtype=float)
    rank_pct = np.empty(n, dtype=float)
    nll = np.empty(n, dtype=float)
    for i in range(n):
        order = np.argsort(D[i])
        true_rank = float(np.where(order == i)[0][0] + 1)
        true_ranks[i] = true_rank
        rank_pct[i] = true_rank / n

        scale = np.std(D[i]) + 1e-9
        logits = -D[i] / scale
        nll[i] = -(logits[i] - logsumexp(logits))

    top1 = float(np.mean(true_ranks <= 1))
    top3 = float(np.mean(true_ranks <= min(3, n)))
    top5 = float(np.mean(true_ranks <= min(5, n)))
    chance_nll = float(np.log(n))
    return {
        "auroc": auroc,
        "rank_pct_mean": float(np.mean(rank_pct)),
        "rank_pct_median": float(np.median(rank_pct)),
        "nll_mean": float(np.mean(nll)),
        "nll_relative_to_chance": float(np.mean(nll) / chance_nll),
        "top1": top1,
        "top3": top3,
        "top5": top5,
        "rank_pct_values": rank_pct,
    }


def evaluate_block(
    A_block: np.ndarray,
    B_block: np.ndarray,
    shrinkage: float,
) -> Dict[str, float | np.ndarray]:
    Az, Bz = zscore_train_test(A_block, B_block)
    VI = shrink_cov_inv(np.vstack([Az, Bz]), shrinkage=shrinkage)
    D = pairwise_mahalanobis(Az, Bz, VI)
    return identity_metrics_from_distance(D)


def run_analysis(
    trial_df: pd.DataFrame,
    mediators: List[str],
    mediator_weights: np.ndarray,
    split_half_iters: int,
    min_people_per_iter: int,
    shrinkage: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows: List[Dict] = []
    rank_rows: List[Dict] = []

    for it in range(split_half_iters):
        data = build_iteration_dataset(trial_df, mediators, min_people_per_iter, rng)
        if data is None:
            continue

        k = len(mediators)
        A = data["A"]
        B = data["B"]
        Aw = A.copy()
        Bw = B.copy()
        Aw[:, 3:] = Aw[:, 3:] * mediator_weights.reshape(1, -1)
        Bw[:, 3:] = Bw[:, 3:] * mediator_weights.reshape(1, -1)
        ci_end = 3 + 2 * k
        d_start = ci_end
        blocks = {
            "delta_only": (A[:, 0:1], B[:, 0:1]),
            "delta_plus_cirt": (A[:, 0:3], B[:, 0:3]),
            "delta_plus_cirt_plus_mediator_delta": (
                np.hstack([A[:, 0:3], A[:, d_start : d_start + k]]),
                np.hstack([B[:, 0:3], B[:, d_start : d_start + k]]),
            ),
            "delta_plus_cirt_plus_mediator_ci": (
                np.hstack([A[:, 0:3], A[:, 3:ci_end]]),
                np.hstack([B[:, 0:3], B[:, 3:ci_end]]),
            ),
            "full": (A, B),
            "full_weighted": (Aw, Bw),
        }

        for block, (Ab, Bb) in blocks.items():
            m = evaluate_block(Ab, Bb, shrinkage=shrinkage)
            rows.append(
                {
                    "iter": it,
                    "block": block,
                    "n_people": int(A.shape[0]),
                    "auroc": float(m["auroc"]),
                    "rank_pct_mean": float(m["rank_pct_mean"]),
                    "rank_pct_median": float(m["rank_pct_median"]),
                    "nll_mean": float(m["nll_mean"]),
                    "nll_relative_to_chance": float(m["nll_relative_to_chance"]),
                    "top1": float(m["top1"]),
                    "top3": float(m["top3"]),
                    "top5": float(m["top5"]),
                }
            )
            rp = np.asarray(m["rank_pct_values"], dtype=float)
            for v in rp:
                rank_rows.append({"iter": it, "block": block, "rank_percentile": float(v)})

    return pd.DataFrame(rows), pd.DataFrame(rank_rows)


def plot_results(metrics_df: pd.DataFrame, ranks_df: pd.DataFrame, output_png: Path) -> None:
    focus_blocks = ["delta_only", "delta_plus_cirt", "full_weighted"]
    label_map = {
        "delta_only": "ΔRT only",
        "delta_plus_cirt": "ΔRT+cRT+iRT",
        "full_weighted": "ΔRT+cRT+iRT+Mediators",
    }
    order = focus_blocks

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    ax1, ax2, ax3, ax4, ax5, ax6 = axes.ravel()

    if not metrics_df.empty:
        au = [metrics_df.loc[metrics_df["block"] == b, "auroc"].dropna().to_numpy(float) for b in order]
        rp = [metrics_df.loc[metrics_df["block"] == b, "rank_pct_median"].dropna().to_numpy(float) for b in order]
        nl = [metrics_df.loc[metrics_df["block"] == b, "nll_relative_to_chance"].dropna().to_numpy(float) for b in order]
        t1 = [metrics_df.loc[metrics_df["block"] == b, "top1"].dropna().to_numpy(float) for b in order]

        ax1.boxplot(au, tick_labels=[label_map[b] for b in order], showfliers=False)
        ax1.axhline(0.5, color="#4d4d4d", linestyle=":", linewidth=3.0, zorder=20)

        ax2.boxplot(rp, tick_labels=[label_map[b] for b in order], showfliers=False)
        ax2.axhline(0.5, color="#4d4d4d", linestyle=":", linewidth=3.0, zorder=20)

        ax3.boxplot(nl, tick_labels=[label_map[b] for b in order], showfliers=False)
        ax3.axhline(1.0, color="#4d4d4d", linestyle=":", linewidth=3.0, zorder=20)

        ax4.boxplot(t1, tick_labels=[label_map[b] for b in order], showfliers=False)
        chance_top1 = np.nanmedian(1.0 / metrics_df["n_people"].to_numpy(float))
        ax4.axhline(chance_top1, color="#4d4d4d", linestyle=":", linewidth=3.0, zorder=20)

        d = metrics_df.pivot(index="iter", columns="block", values="auroc").dropna()
        if not d.empty:
            ax5.scatter(d["delta_plus_cirt"], d["full_weighted"], s=20, alpha=0.75, color="#1f77b4")
            lo = float(
                np.nanmin(
                    np.r_[
                        d["delta_plus_cirt"].to_numpy(),
                        d["full_weighted"].to_numpy(),
                    ]
                )
            )
            hi = float(
                np.nanmax(
                    np.r_[
                        d["delta_plus_cirt"].to_numpy(),
                        d["full_weighted"].to_numpy(),
                    ]
                )
            )
            ax5.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1, color="0.5")

        if not ranks_df.empty:
            ax6.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color="#4d4d4d", label="Chance")
            for b in order:
                x = ranks_df.loc[ranks_df["block"] == b, "rank_percentile"].dropna().to_numpy(float)
                if len(x) == 0:
                    continue
                x = np.sort(x)
                y = np.arange(1, len(x) + 1, dtype=float) / len(x)
                ax6.plot(x, y, linewidth=2, label=label_map[b])
            ax6.legend(frameon=False, fontsize=8)
    else:
        for ax in axes.ravel():
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center")

    ax1.set_title("Within-vs-Between Separability (AUROC)\ndotted line = chance (0.5)")
    ax1.set_ylabel("AUROC (higher better)")
    ax1.tick_params(axis="x", labelrotation=20)
    ax1.grid(axis="y", alpha=0.2, linewidth=0.5)

    ax2.set_title("True-Match Rank Percentile (Median)\ndotted line = chance (0.5)")
    ax2.set_ylabel("Rank percentile (lower better)")
    ax2.tick_params(axis="x", labelrotation=20)
    ax2.grid(axis="y", alpha=0.2, linewidth=0.5)

    ax3.set_title("True-ID NLL / Chance-NLL\ndotted line = chance (1.0)")
    ax3.set_ylabel("Relative NLL (lower better)")
    ax3.tick_params(axis="x", labelrotation=20)
    ax3.grid(axis="y", alpha=0.2, linewidth=0.5)

    ax4.set_title("Top1 (Secondary)\ndotted line = chance")
    ax4.set_ylabel("Top1 accuracy")
    ax4.tick_params(axis="x", labelrotation=20)
    ax4.grid(axis="y", alpha=0.2, linewidth=0.5)

    ax5.set_title("Per-Split AUROC: ΔRT+cRT+iRT vs +Mediators")
    ax5.set_xlabel("AUROC (ΔRT+cRT+iRT)")
    ax5.set_ylabel("AUROC (Full variants)")
    ax5.grid(alpha=0.2, linewidth=0.5)

    ax6.set_title("True-Match Rank CDF")
    ax6.set_xlabel("Rank percentile of true match (lower better)")
    ax6.set_ylabel("Cumulative proportion")
    ax6.set_xlim(0, 1)
    ax6.set_ylim(0, 1)
    ax6.grid(alpha=0.2, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    mediators = choose_top_mediators(args.assoc_csv, args.top_k_mediators)
    trial_df = pd.read_csv(args.trial_features_csv)
    cols = ["pid", "trial_id", "session_id", "session_timestamp", "rule_type", "condition", "rt_sec"] + mediators
    trial_df = trial_df[cols].copy()
    for c in ["rt_sec"] + mediators:
        trial_df[c] = pd.to_numeric(trial_df[c], errors="coerce")
    trial_df = trial_df.dropna(subset=["pid", "condition", "rt_sec"] + mediators).copy()
    trial_df = trial_df[trial_df["condition"].isin(["Congruent", "Incongruent"])].copy()

    trial_df = filter_scope_trials(
        trial_df=trial_df,
        rule_type=args.rule_type,
        first_session_only=args.first_session_only,
        min_trials_per_condition=args.min_trials_per_condition,
    )
    if trial_df.empty:
        print("[WARN] No eligible scoped trials.")
        return

    rel_df = estimate_mediator_reliability(
        trial_df=trial_df,
        mediators=mediators,
        n_iters=args.reliability_iters,
        min_people_per_iter=args.min_people_per_iter,
        seed=args.seed + 101,
    )
    k = len(mediators)
    if rel_df.empty:
        mediator_weights = np.ones(3 * k, dtype=float)
        print("[WARN] Mediator reliability estimation failed; using equal weights.")
    else:
        w = rel_df.pivot(index="mediator", columns="component", values="weight").reindex(mediators)
        w = w.fillna(0.0)
        mediator_weights = np.r_[
            w["congruent"].to_numpy(float),
            w["incongruent"].to_numpy(float),
            w["delta"].to_numpy(float),
        ]

    metrics_df, ranks_df = run_analysis(
        trial_df=trial_df,
        mediators=mediators,
        mediator_weights=mediator_weights,
        split_half_iters=args.split_half_iters,
        min_people_per_iter=args.min_people_per_iter,
        shrinkage=args.shrinkage,
        seed=args.seed,
    )
    if metrics_df.empty:
        print("[WARN] No successful split-half iterations. Try reducing --min-people-per-iter.")
        return

    metrics_csv = args.output_dir / "identity_progression_metrics.csv"
    ranks_csv = args.output_dir / "identity_progression_rank_percentiles.csv"
    rel_csv = args.output_dir / "identity_progression_mediator_reliability.csv"
    fig_png = args.output_dir / "identity_progression_summary.png"
    summary_json = args.output_dir / "identity_progression_summary.json"

    metrics_df.to_csv(metrics_csv, index=False)
    ranks_df.to_csv(ranks_csv, index=False)
    rel_df.to_csv(rel_csv, index=False)
    plot_results(metrics_df, ranks_df, fig_png)

    p = metrics_df.pivot(index="iter", columns="block", values="auroc").dropna()
    progressive_auroc_weighted = (
        float(
            np.mean(
                (p["delta_only"] < p["delta_plus_cirt"])
                & (p["delta_plus_cirt"] < p["full_weighted"])
            )
        )
        if not p.empty
        else np.nan
    )
    p2 = metrics_df.pivot(index="iter", columns="block", values="rank_pct_median").dropna()
    progressive_rank_weighted = (
        float(
            np.mean(
                (p2["delta_only"] > p2["delta_plus_cirt"])
                & (p2["delta_plus_cirt"] > p2["full_weighted"])
            )
        )
        if not p2.empty
        else np.nan
    )
    p3 = metrics_df.pivot(index="iter", columns="block", values="nll_relative_to_chance").dropna()
    progressive_nll_weighted = (
        float(
            np.mean(
                (p3["delta_only"] > p3["delta_plus_cirt"])
                & (p3["delta_plus_cirt"] > p3["full_weighted"])
            )
        )
        if not p3.empty
        else np.nan
    )

    summary = {
        "analysis_rule_type": args.rule_type,
        "analysis_first_session_only": bool(args.first_session_only),
        "selected_mediators": mediators,
        "mediator_reliability_weights": {
            m: {
                "congruent": float(rel_df.loc[(rel_df["mediator"] == m) & (rel_df["component"] == "congruent"), "weight"].iloc[0])
                if not rel_df.empty
                else 1.0,
                "incongruent": float(rel_df.loc[(rel_df["mediator"] == m) & (rel_df["component"] == "incongruent"), "weight"].iloc[0])
                if not rel_df.empty
                else 1.0,
                "delta": float(rel_df.loc[(rel_df["mediator"] == m) & (rel_df["component"] == "delta"), "weight"].iloc[0])
                if not rel_df.empty
                else 1.0,
            }
            for m in mediators
        },
        "split_half_iters_requested": int(args.split_half_iters),
        "split_half_iters_completed": int(metrics_df["iter"].nunique()),
        "median_n_people_per_iter": float(metrics_df.groupby("iter")["n_people"].first().median()),
        "median_auroc": {
            b: float(metrics_df.loc[metrics_df["block"] == b, "auroc"].median())
            for b in [
                "delta_only",
                "delta_plus_cirt",
                "delta_plus_cirt_plus_mediator_delta",
                "delta_plus_cirt_plus_mediator_ci",
                "full",
                "full_weighted",
            ]
        },
        "median_rank_pct": {
            b: float(metrics_df.loc[metrics_df["block"] == b, "rank_pct_median"].median())
            for b in [
                "delta_only",
                "delta_plus_cirt",
                "delta_plus_cirt_plus_mediator_delta",
                "delta_plus_cirt_plus_mediator_ci",
                "full",
                "full_weighted",
            ]
        },
        "median_nll_rel_chance": {
            b: float(metrics_df.loc[metrics_df["block"] == b, "nll_relative_to_chance"].median())
            for b in [
                "delta_only",
                "delta_plus_cirt",
                "delta_plus_cirt_plus_mediator_delta",
                "delta_plus_cirt_plus_mediator_ci",
                "full",
                "full_weighted",
            ]
        },
        "progressive_fraction_auroc_weighted": progressive_auroc_weighted,
        "progressive_fraction_rank_weighted": progressive_rank_weighted,
        "progressive_fraction_nll_weighted": progressive_nll_weighted,
    }
    with summary_json.open("w") as f:
        json.dump(summary, f, indent=2)

    print(f"[INFO] Scope: rule_type={args.rule_type}, first_session_only={args.first_session_only}")
    print(f"[INFO] Selected mediators: {mediators}")
    print(f"[INFO] Iterations completed: {metrics_df['iter'].nunique()}/{args.split_half_iters}")
    print(
        "[INFO] Median AUROC: "
        f"Δ={summary['median_auroc']['delta_only']:.3f}, "
        f"Δ+c+i={summary['median_auroc']['delta_plus_cirt']:.3f}, "
        f"Full(w)={summary['median_auroc']['full_weighted']:.3f}"
    )
    print(
        "[INFO] Median rank percentile: "
        f"Δ={summary['median_rank_pct']['delta_only']:.3f}, "
        f"Δ+c+i={summary['median_rank_pct']['delta_plus_cirt']:.3f}, "
        f"Full(w)={summary['median_rank_pct']['full_weighted']:.3f}"
    )
    print(
        "[INFO] Median NLL/chance: "
        f"Δ={summary['median_nll_rel_chance']['delta_only']:.3f}, "
        f"Δ+c+i={summary['median_nll_rel_chance']['delta_plus_cirt']:.3f}, "
        f"Full(w)={summary['median_nll_rel_chance']['full_weighted']:.3f}"
    )
    print(
        "[INFO] Progressive fractions (Δ -> Δ+c+i -> +Mediators): "
        f"AUROC={summary['progressive_fraction_auroc_weighted']:.3f}, "
        f"rank={summary['progressive_fraction_rank_weighted']:.3f}, "
        f"NLL={summary['progressive_fraction_nll_weighted']:.3f}"
    )
    if not rel_df.empty:
        print("[INFO] Mediator reliability weights by component:")
        for _, r in rel_df.iterrows():
            print(f"  - {r['mediator']} [{r['component']}]: r={r['median_r']:.3f}, w={r['weight']:.3f}")
    print(f"[INFO] Wrote: {metrics_csv}")
    print(f"[INFO] Wrote: {ranks_csv}")
    print(f"[INFO] Wrote: {rel_csv}")
    print(f"[INFO] Wrote: {fig_png}")
    print(f"[INFO] Wrote: {fig_png.with_suffix('.pdf')}")
    print(f"[INFO] Wrote: {summary_json}")


if __name__ == "__main__":
    main()
