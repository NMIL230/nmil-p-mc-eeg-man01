#!/usr/bin/env python3
"""
Person-level uniqueness from Nether Knight mediator profiles.

Pipeline:
1) Build session-level delta profiles from trial-level mediator table:
      delta = mean(Incongruent) - mean(Congruent)
2) Select top-K mediator correlates with delta RT.
3) Evaluate person identification from session profiles:
      top-1 / top-3 / top-5 / top-7 nearest-session identification
4) Quantify overlap:
      within-person vs between-person distance distributions
5) Save summary tables and diagnostics plots.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Assess participant uniqueness from NK mediator profiles.")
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
        default=PROJECT_ROOT / "manuscript-1-figures" / "NetherKnightMediators" / "PersonUniqueness",
    )
    parser.add_argument("--top-k-mediators", type=int, default=7)
    parser.add_argument("--min-trials-per-condition", type=int, default=5)
    parser.add_argument("--min-sessions-per-person", type=int, default=2)
    parser.add_argument("--permutations", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--z-trim", type=float, default=3.0, help="Drop people beyond |z| cutoff in distinctiveness panel.")
    parser.add_argument("--split-half-iters", type=int, default=300)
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
    return parser.parse_args()


def choose_top_mediators(assoc_csv: Path, top_k: int) -> List[str]:
    assoc = pd.read_csv(assoc_csv)
    assoc = assoc[assoc["mediator"].str.startswith("delta_")].copy()
    assoc = assoc[assoc["mediator"] != "delta_rt_sec"].copy()
    assoc = assoc.sort_values("pearson_p", na_position="last")
    mediators = [m.replace("delta_", "", 1) for m in assoc["mediator"].head(top_k).tolist()]
    return mediators


def build_session_profiles(
    trial_df: pd.DataFrame,
    mediators: List[str],
    min_trials_per_condition: int,
) -> pd.DataFrame:
    keep_cols = ["pid", "session_id", "session_timestamp", "rule_type", "condition", "trial_id", "rt_sec"] + mediators
    work = trial_df[keep_cols].copy()

    grouped = (
        work.groupby(["pid", "session_id", "session_timestamp", "rule_type", "condition"], as_index=False)
        .agg(
            n_trials=("trial_id", "count"),
            rt_sec=("rt_sec", "mean"),
            **{m: (m, "mean") for m in mediators},
        )
    )

    counts = grouped.pivot_table(
        index=["pid", "session_id", "session_timestamp", "rule_type"],
        columns="condition",
        values="n_trials",
        fill_value=0,
    )
    valid_idx = counts[
        (counts.get("Congruent", 0) >= min_trials_per_condition)
        & (counts.get("Incongruent", 0) >= min_trials_per_condition)
    ].index
    grouped = grouped.set_index(["pid", "session_id", "session_timestamp", "rule_type"]).loc[valid_idx].reset_index()

    wide = grouped.pivot_table(
        index=["pid", "session_id", "session_timestamp", "rule_type"],
        columns="condition",
    )
    wide.columns = [f"{a}_{b}" for a, b in wide.columns]
    wide = wide.reset_index()

    rows: List[Dict] = []
    for r in wide.to_dict(orient="records"):
        rt_c = r.get("rt_sec_Congruent", np.nan)
        rt_i = r.get("rt_sec_Incongruent", np.nan)
        out = {
            "pid": r["pid"],
            "session_id": r["session_id"],
            "session_timestamp": r["session_timestamp"],
            "rule_type": r["rule_type"],
            "n_trials_congruent": r.get("n_trials_Congruent", np.nan),
            "n_trials_incongruent": r.get("n_trials_Incongruent", np.nan),
            "rt_congruent_sec": rt_c,
            "rt_incongruent_sec": rt_i,
            "delta_rt_sec": rt_i - rt_c,
        }
        for m in mediators:
            out[f"delta_{m}"] = r.get(f"{m}_Incongruent", np.nan) - r.get(f"{m}_Congruent", np.nan)
        rows.append(out)
    return pd.DataFrame(rows)


def id_metrics(dist: np.ndarray, labels: np.ndarray, ks: List[int] | None = None) -> Dict[str, float]:
    if ks is None:
        ks = [1, 3, 5, 7]
    n = len(labels)
    if n < 2:
        return {f"top{k}": np.nan for k in ks}
    hits = {k: 0 for k in ks}
    for i in range(n):
        order = np.argsort(dist[i])
        order = order[order != i]
        ranked_labels = labels[order]
        for k in ks:
            kk = min(k, max(len(ranked_labels), 1))
            hits[k] += int(labels[i] in ranked_labels[:kk])
    return {f"top{k}": hits[k] / n for k in ks}


def chance_baseline(labels: np.ndarray) -> float:
    n = len(labels)
    if n < 2:
        return float("nan")
    chance = []
    for i in range(n):
        gallery = np.delete(labels, i)
        chance.append(1.0 / len(np.unique(gallery)))
    return float(np.mean(chance))


def permutation_top1(dist: np.ndarray, labels: np.ndarray, n_perm: int, rng: np.random.Generator) -> np.ndarray:
    n = len(labels)
    if n < 2:
        return np.array([], dtype=float)
    vals = np.zeros(n_perm, dtype=float)
    for p in range(n_perm):
        shuf = labels[rng.permutation(n)]
        correct = 0
        for i in range(n):
            order = np.argsort(dist[i])
            order = order[order != i]
            pred = shuf[order[0]]
            correct += int(pred == shuf[i])
        vals[p] = correct / n
    return vals


def within_between(dist: np.ndarray, labels: np.ndarray) -> Dict[str, float]:
    n = len(labels)
    if n < 2:
        return {
            "within_mean": np.nan,
            "between_mean": np.nan,
            "within_median": np.nan,
            "between_median": np.nan,
            "mannwhitney_u": np.nan,
            "mannwhitney_p_less": np.nan,
            "n_within_pairs": 0,
            "n_between_pairs": 0,
        }
    iu = np.triu_indices(n, 1)
    d = dist[iu]
    same = labels[iu[0]] == labels[iu[1]]
    within = d[same]
    between = d[~same]
    if len(within) == 0 or len(between) == 0:
        u_stat, u_p = np.nan, np.nan
    else:
        u_stat, u_p = stats.mannwhitneyu(within, between, alternative="less")
    return {
        "within_mean": float(np.mean(within)),
        "between_mean": float(np.mean(between)),
        "within_median": float(np.median(within)),
        "between_median": float(np.median(between)),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p_less": float(u_p),
        "n_within_pairs": int(len(within)),
        "n_between_pairs": int(len(between)),
    }


def plot_diagnostics(
    X_scaled: np.ndarray,
    session_df: pd.DataFrame,
    dist: np.ndarray,
    output_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    ax_pca, ax_hist, ax_rt = axes

    # PCA panel
    pca = PCA(n_components=2, random_state=0)
    pcs = pca.fit_transform(X_scaled)
    ax_pca.scatter(pcs[:, 0], pcs[:, 1], s=25, alpha=0.8, color="#2c2c2c")
    for pid, idx in session_df.groupby("pid").indices.items():
        idx = np.array(list(idx), dtype=int)
        if len(idx) >= 2:
            ax_pca.plot(pcs[idx, 0], pcs[idx, 1], color="#808080", alpha=0.25, linewidth=0.8)
    ax_pca.set_title(
        f"PCA of Session Profiles\nExplained: {pca.explained_variance_ratio_[0]:.2f}, {pca.explained_variance_ratio_[1]:.2f}"
    )
    ax_pca.set_xlabel("PC1")
    ax_pca.set_ylabel("PC2")
    ax_pca.grid(alpha=0.2, linewidth=0.5)

    # Within vs between distances
    n = len(session_df)
    iu = np.triu_indices(n, 1)
    d = dist[iu]
    labels = session_df["pid"].to_numpy()
    same = labels[iu[0]] == labels[iu[1]]
    within = d[same]
    between = d[~same]
    bins = np.histogram_bin_edges(np.concatenate([within, between]), bins=40)
    ax_hist.hist(within, bins=bins, density=True, alpha=0.45, color="#1f77b4", label=f"Within (n={len(within)})")
    ax_hist.hist(between, bins=bins, density=True, alpha=0.45, color="#d62728", label=f"Between (n={len(between)})")
    ax_hist.set_title("Distance Overlap")
    ax_hist.set_xlabel("Cosine distance")
    ax_hist.set_ylabel("Density")
    ax_hist.legend(frameon=False)
    ax_hist.grid(alpha=0.2, linewidth=0.5)

    # Delta RT distribution by participant median profile
    rt = session_df["delta_rt_sec"].to_numpy(float)
    ax_rt.hist(rt, bins=30, color="#4d4d4d", alpha=0.8)
    ax_rt.axvline(np.median(rt), color="#1f77b4", linestyle="--", linewidth=1.4, label=f"Median={np.median(rt):.3f}s")
    ax_rt.axvline(0, color="0.5", linewidth=0.8)
    ax_rt.set_title("Session ΔRT Distribution")
    ax_rt.set_xlabel("ΔRT (Incongruent - Congruent), s")
    ax_rt.set_ylabel("Count")
    ax_rt.legend(frameon=False)
    ax_rt.grid(alpha=0.2, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def _labelize_feature(feature_name: str) -> str:
    return feature_name.replace("delta_", "").replace("_", " ")


def _zscore_matrix(X: np.ndarray) -> np.ndarray:
    return (X - np.nanmean(X, axis=0, keepdims=True)) / (np.nanstd(X, axis=0, keepdims=True) + 1e-9)


def _zscore_vector(x: np.ndarray) -> np.ndarray:
    return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-9)


def _nearest_neighbor_distances(X: np.ndarray, pids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = len(X)
    if n < 2:
        return np.full(n, np.nan, dtype=float), np.array([""] * n, dtype=object)
    d = pairwise_distances(X, metric="euclidean")
    np.fill_diagonal(d, np.inf)
    nn_idx = np.argmin(d, axis=1)
    nn_dist = d[np.arange(n), nn_idx]
    return nn_dist, pids[nn_idx]


def build_person_distinctiveness(person_fp: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
    if person_fp.empty:
        return pd.DataFrame(columns=["pid"])

    work = person_fp[["pid", "rt_congruent_sec", "rt_incongruent_sec", "delta_rt_sec"] + feature_cols].copy()
    for c in ["rt_congruent_sec", "rt_incongruent_sec", "delta_rt_sec"] + feature_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=["rt_congruent_sec", "rt_incongruent_sec", "delta_rt_sec"] + feature_cols).copy()
    if work.empty:
        return pd.DataFrame(columns=["pid"])

    pids = work["pid"].astype(str).to_numpy()
    rt_c = work["rt_congruent_sec"].to_numpy(float)
    rt_i = work["rt_incongruent_sec"].to_numpy(float)
    rt_delta = work["delta_rt_sec"].to_numpy(float)
    med = work[feature_cols].to_numpy(float)

    delta_z = _zscore_vector(rt_delta).reshape(-1, 1)
    delta_plus_means_z = _zscore_matrix(np.column_stack([rt_delta, rt_c, rt_i]))
    med_z = _zscore_matrix(med)
    delta_plus_mediator_z = _zscore_matrix(np.column_stack([rt_delta, med]))
    full_z = _zscore_matrix(np.column_stack([rt_delta, rt_c, rt_i, med]))

    delta_nn, delta_nn_pid = _nearest_neighbor_distances(delta_z, pids)
    delta_plus_means_nn, delta_plus_means_nn_pid = _nearest_neighbor_distances(delta_plus_means_z, pids)
    med_nn, med_nn_pid = _nearest_neighbor_distances(med_z, pids)
    delta_plus_mediator_nn, delta_plus_mediator_nn_pid = _nearest_neighbor_distances(delta_plus_mediator_z, pids)
    full_nn, full_nn_pid = _nearest_neighbor_distances(full_z, pids)

    out = work[["pid", "rt_congruent_sec", "rt_incongruent_sec", "delta_rt_sec"]].copy()
    out["nearest_neighbor_dist_delta_only"] = delta_nn
    out["nearest_neighbor_pid_delta_only"] = delta_nn_pid
    out["nearest_neighbor_dist_delta_plus_cirt"] = delta_plus_means_nn
    out["nearest_neighbor_pid_delta_plus_cirt"] = delta_plus_means_nn_pid
    out["nearest_neighbor_dist_mediator"] = med_nn
    out["nearest_neighbor_pid_mediator"] = med_nn_pid
    out["nearest_neighbor_dist_delta_plus_mediator"] = delta_plus_mediator_nn
    out["nearest_neighbor_pid_delta_plus_mediator"] = delta_plus_mediator_nn_pid
    out["nearest_neighbor_dist_delta_plus_cirt_plus_mediator"] = full_nn
    out["nearest_neighbor_pid_delta_plus_cirt_plus_mediator"] = full_nn_pid
    out["nn_z_delta_only"] = _zscore_vector(delta_nn)
    out["nn_z_delta_plus_cirt"] = _zscore_vector(delta_plus_means_nn)
    out["nn_z_mediator"] = _zscore_vector(med_nn)
    out["nn_z_delta_plus_mediator"] = _zscore_vector(delta_plus_mediator_nn)
    out["nn_z_delta_plus_cirt_plus_mediator"] = _zscore_vector(full_nn)
    out["gain_delta_plus_cirt_vs_delta_z"] = out["nn_z_delta_plus_cirt"] - out["nn_z_delta_only"]
    out["gain_mediator_vs_delta_z"] = out["nn_z_mediator"] - out["nn_z_delta_only"]
    out["gain_delta_plus_mediator_vs_delta_z"] = out["nn_z_delta_plus_mediator"] - out["nn_z_delta_only"]
    out["gain_full_vs_delta_z"] = out["nn_z_delta_plus_cirt_plus_mediator"] - out["nn_z_delta_only"]
    return out.sort_values("gain_full_vs_delta_z", ascending=False, na_position="last")


def plot_interpretation(
    person_fp: pd.DataFrame,
    feature_cols: List[str],
    output_png: Path,
    z_trim: float,
) -> pd.DataFrame:
    person_idx = person_fp.set_index("pid")
    person_mean = person_idx[feature_cols].copy()
    person_z = (person_mean - person_mean.mean(axis=0)) / (person_mean.std(axis=0, ddof=0) + 1e-9)

    # Sort participants by overall RT interference effect (highest delta RT at top).
    rt_effect = pd.to_numeric(person_idx.reindex(person_z.index)["delta_rt_sec"], errors="coerce").to_numpy(float)
    row_order = np.argsort(np.where(np.isfinite(rt_effect), -rt_effect, np.inf), kind="mergesort")
    col_order = np.arange(len(feature_cols))
    if len(feature_cols) >= 3:
        col_order = leaves_list(linkage(person_z.to_numpy().T, method="average", metric="euclidean"))

    z_ord = person_z.to_numpy()[row_order][:, col_order]
    pids_ord = person_z.index.to_numpy()[row_order]
    feats_ord = np.array(feature_cols)[col_order]

    dominant = person_z.abs().idxmax(axis=1).str.replace("^delta_", "", regex=True)
    dom_counts = dominant.value_counts().sort_values(ascending=True)

    distinctiveness = build_person_distinctiveness(person_fp, feature_cols)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6), gridspec_kw={"width_ratios": [2.8, 1.8, 1.2]})
    ax_heat, ax_rel, ax_dom = axes

    vmax = max(1.5, np.nanpercentile(np.abs(z_ord), 95))
    im = ax_heat.imshow(z_ord, aspect="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    ax_heat.set_title("Person Mediator Fingerprints (sorted by ΔRT)")
    ax_heat.set_xlabel("Mediator delta features")
    ax_heat.set_ylabel("Participant")
    ax_heat.set_xticks(np.arange(len(feats_ord)))
    ax_heat.set_xticklabels([_labelize_feature(f) for f in feats_ord], rotation=45, ha="right", fontsize=8)
    ax_heat.set_yticks(np.arange(len(pids_ord)))
    ax_heat.set_yticklabels(pids_ord, fontsize=7)
    cbar = fig.colorbar(im, ax=ax_heat, fraction=0.03, pad=0.02)
    cbar.set_label("z-score (person mean profile)")

    rel = distinctiveness.dropna(subset=["nn_z_delta_only", "nn_z_delta_plus_mediator"]).copy()
    if np.isfinite(z_trim):
        rel = rel[
            (rel["nn_z_delta_only"].abs() <= z_trim)
            & (rel["nn_z_delta_plus_mediator"].abs() <= z_trim)
        ].copy()
    if not rel.empty:
        sizes = np.full(len(rel), 55.0)
        ax_rel.scatter(
            rel["nn_z_delta_only"],
            rel["nn_z_delta_plus_mediator"],
            s=sizes,
            alpha=0.85,
            c=rel["gain_delta_plus_mediator_vs_delta_z"],
            cmap="coolwarm",
            edgecolor="white",
            linewidth=0.6,
        )
        lo = float(np.nanmin(np.r_[rel["nn_z_delta_only"].to_numpy(), rel["nn_z_delta_plus_mediator"].to_numpy()]))
        hi = float(np.nanmax(np.r_[rel["nn_z_delta_only"].to_numpy(), rel["nn_z_delta_plus_mediator"].to_numpy()]))
        ax_rel.plot([lo, hi], [lo, hi], color="0.5", linestyle="--", linewidth=1)
        for _, rr in rel.iterrows():
            ax_rel.text(
                rr["nn_z_delta_only"] + 0.03,
                rr["nn_z_delta_plus_mediator"] + 0.03,
                str(rr["pid"])[-4:],
                fontsize=7,
                alpha=0.75,
            )
        ax_rel.axvline(np.nanmedian(rel["nn_z_delta_only"]), color="0.6", linestyle=":", linewidth=1)
        ax_rel.axhline(np.nanmedian(rel["nn_z_delta_plus_mediator"]), color="0.6", linestyle=":", linewidth=1)
    ax_rel.set_title("Per-Person Distinctiveness\n(Repeat-Free)")
    ax_rel.set_xlabel("Nearest-neighbor distinctiveness z\n(ΔRT only)")
    ax_rel.set_ylabel("Nearest-neighbor distinctiveness z\n(ΔRT + mediators)")
    ax_rel.grid(alpha=0.2, linewidth=0.5)

    ax_dom.barh(
        [_labelize_feature(m) for m in dom_counts.index.to_list()],
        dom_counts.to_numpy(),
        color="#4d4d4d",
        alpha=0.9,
    )
    ax_dom.set_title("Dominant Mediator Counts")
    ax_dom.set_xlabel("# People")
    ax_dom.grid(axis="x", alpha=0.2, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
    plt.close(fig)

    distinctiveness["dominant_mediator"] = distinctiveness["pid"].map(
        dominant.rename("dominant_mediator").to_dict()
    )
    distinctiveness["kept_in_distinctiveness_panel"] = distinctiveness["pid"].isin(rel["pid"])
    return distinctiveness


def _cross_true_ranks(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    n = len(A)
    if n < 2:
        return np.array([], dtype=float)
    AB = np.vstack([A, B])
    mu = np.mean(AB, axis=0, keepdims=True)
    sd = np.std(AB, axis=0, keepdims=True) + 1e-9
    Az = (A - mu) / sd
    Bz = (B - mu) / sd
    d = pairwise_distances(Az, Bz, metric="euclidean")
    order = np.argsort(d, axis=1)
    return np.array([np.where(order[i] == i)[0][0] + 1 for i in range(n)], dtype=float)


def _cross_id_metrics_from_ranks(ranks: np.ndarray, n: int) -> Dict[str, float]:
    if n < 2 or len(ranks) == 0:
        return {"top1": np.nan, "top3": np.nan, "top5": np.nan, "mean_rank": np.nan, "median_rank": np.nan}
    k3 = min(3, n)
    k5 = min(5, n)
    return {
        "top1": float(np.mean(ranks <= 1)),
        "top3": float(np.mean(ranks <= k3)),
        "top5": float(np.mean(ranks <= k5)),
        "mean_rank": float(np.mean(ranks)),
        "median_rank": float(np.median(ranks)),
    }


def compute_split_half_identification(
    trial_df: pd.DataFrame,
    mediators: List[str],
    min_trials_per_condition: int,
    n_iters: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cols = ["pid", "condition", "rt_sec"] + mediators
    work = trial_df[cols].copy()
    for c in ["rt_sec"] + mediators:
        work[c] = pd.to_numeric(work[c], errors="coerce")
    work = work.dropna(subset=["pid", "condition", "rt_sec"] + mediators).copy()
    work = work[work["condition"].isin(["Congruent", "Incongruent"])].copy()

    pid_trials: Dict[str, Dict[str, pd.DataFrame]] = {}
    for pid, g in work.groupby("pid"):
        gc = g[g["condition"] == "Congruent"].reset_index(drop=True)
        gi = g[g["condition"] == "Incongruent"].reset_index(drop=True)
        if len(gc) >= min_trials_per_condition and len(gi) >= min_trials_per_condition:
            pid_trials[str(pid)] = {"Congruent": gc, "Incongruent": gi}

    rng = np.random.default_rng(seed)
    rows: List[Dict] = []
    rank_rows: List[Dict] = []
    for it in range(n_iters):
        pids = []
        A_delta = []
        B_delta = []
        A_delta_plus_cirt = []
        B_delta_plus_cirt = []
        A_med = []
        B_med = []
        for pid, tr in pid_trials.items():
            gc = tr["Congruent"]
            gi = tr["Incongruent"]
            idxc = rng.permutation(len(gc))
            idxi = rng.permutation(len(gi))
            cutc = len(gc) // 2
            cuti = len(gi) // 2
            if min(cutc, len(gc) - cutc, cuti, len(gi) - cuti) < 2:
                continue

            gc_a = gc.iloc[idxc[:cutc]]
            gc_b = gc.iloc[idxc[cutc:]]
            gi_a = gi.iloc[idxi[:cuti]]
            gi_b = gi.iloc[idxi[cuti:]]

            a_c = float(gc_a["rt_sec"].mean())
            b_c = float(gc_b["rt_sec"].mean())
            a_i = float(gi_a["rt_sec"].mean())
            b_i = float(gi_b["rt_sec"].mean())
            a_d = a_i - a_c
            b_d = b_i - b_c
            a_med = (gi_a[mediators].mean() - gc_a[mediators].mean()).to_numpy(float)
            b_med = (gi_b[mediators].mean() - gc_b[mediators].mean()).to_numpy(float)

            pids.append(pid)
            A_delta.append([a_d])
            B_delta.append([b_d])
            A_delta_plus_cirt.append([a_d, a_c, a_i])
            B_delta_plus_cirt.append([b_d, b_c, b_i])
            A_med.append(a_med)
            B_med.append(b_med)

        if len(pids) < 4:
            continue

        A_delta_arr = np.array(A_delta, dtype=float)
        B_delta_arr = np.array(B_delta, dtype=float)
        A_delta_plus_cirt_arr = np.array(A_delta_plus_cirt, dtype=float)
        B_delta_plus_cirt_arr = np.array(B_delta_plus_cirt, dtype=float)
        A_med_arr = np.array(A_med, dtype=float)
        B_med_arr = np.array(B_med, dtype=float)

        method_data = {
            "delta_only": (A_delta_arr, B_delta_arr),
            "delta_plus_cirt": (A_delta_plus_cirt_arr, B_delta_plus_cirt_arr),
            "mediator_only": (A_med_arr, B_med_arr),
            "delta_plus_mediator": (np.hstack([A_delta_arr, A_med_arr]), np.hstack([B_delta_arr, B_med_arr])),
            "delta_plus_cirt_plus_mediator": (
                np.hstack([A_delta_plus_cirt_arr, A_med_arr]),
                np.hstack([B_delta_plus_cirt_arr, B_med_arr]),
            ),
        }
        for method, (A, B) in method_data.items():
            ranks = _cross_true_ranks(A, B)
            m = _cross_id_metrics_from_ranks(ranks, len(pids))
            rows.append(
                {
                    "iter": it,
                    "method": method,
                    "n_people": len(pids),
                    "top1": m["top1"],
                    "top3": m["top3"],
                    "top5": m["top5"],
                    "mean_rank": m["mean_rank"],
                    "median_rank": m["median_rank"],
                }
            )
            for r in ranks:
                rank_rows.append(
                    {
                        "iter": it,
                        "method": method,
                        "n_people": len(pids),
                        "true_rank": int(r),
                        "rank_fraction": float(r / len(pids)),
                    }
                )

    return pd.DataFrame(rows), pd.DataFrame(rank_rows)


def plot_beyond_rt_summary(
    distinctiveness_df: pd.DataFrame,
    split_half_df: pd.DataFrame,
    split_half_rank_df: pd.DataFrame,
    output_png: Path,
    z_trim: float,
) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(17, 13))
    ax1, ax2, ax3, ax4, ax5, ax6, ax7, ax8, ax9 = axes.ravel()

    plot_df = distinctiveness_df.dropna(
        subset=[
            "nn_z_delta_only",
            "nn_z_delta_plus_cirt",
            "nn_z_mediator",
            "nn_z_delta_plus_mediator",
            "nn_z_delta_plus_cirt_plus_mediator",
        ]
    ).copy()
    if np.isfinite(z_trim):
        plot_df = plot_df[
            (plot_df["nn_z_delta_only"].abs() <= z_trim)
            & (plot_df["nn_z_delta_plus_cirt"].abs() <= z_trim)
            & (plot_df["nn_z_mediator"].abs() <= z_trim)
            & (plot_df["nn_z_delta_plus_mediator"].abs() <= z_trim)
            & (plot_df["nn_z_delta_plus_cirt_plus_mediator"].abs() <= z_trim)
        ].copy()

    def _scatter(ax: plt.Axes, x: str, y: str, title: str) -> None:
        if plot_df.empty:
            ax.set_title(title)
            ax.text(0.5, 0.5, "No points", transform=ax.transAxes, ha="center", va="center")
            return
        ax.scatter(plot_df[x], plot_df[y], s=48, alpha=0.8, color="#2c2c2c", edgecolor="white", linewidth=0.5)
        lo = float(np.nanmin(np.r_[plot_df[x].to_numpy(), plot_df[y].to_numpy()]))
        hi = float(np.nanmax(np.r_[plot_df[x].to_numpy(), plot_df[y].to_numpy()]))
        ax.plot([lo, hi], [lo, hi], linestyle="--", linewidth=1, color="0.5")
        pct = 100.0 * float(np.mean(plot_df[y] > plot_df[x]))
        ax.set_title(f"{title}\nAbove diagonal: {pct:.1f}%")
        ax.grid(alpha=0.2, linewidth=0.5)

    _scatter(ax1, "nn_z_delta_only", "nn_z_delta_plus_cirt", "Distinctiveness: ΔRT vs (ΔRT+cRT+iRT)")
    ax1.set_xlabel("ΔRT-only nearest-neighbor distinctiveness z")
    ax1.set_ylabel("(ΔRT+cRT+iRT) nearest-neighbor distinctiveness z")

    _scatter(ax2, "nn_z_delta_only", "nn_z_mediator", "Distinctiveness: ΔRT vs Mediators-only")
    ax2.set_xlabel("ΔRT-only nearest-neighbor distinctiveness z")
    ax2.set_ylabel("Mediators-only nearest-neighbor distinctiveness z")

    _scatter(ax3, "nn_z_delta_only", "nn_z_delta_plus_mediator", "Distinctiveness: ΔRT vs (ΔRT+Mediators)")
    ax3.set_xlabel("ΔRT-only nearest-neighbor distinctiveness z")
    ax3.set_ylabel("(ΔRT+Mediators) nearest-neighbor distinctiveness z")

    _scatter(
        ax4,
        "nn_z_delta_only",
        "nn_z_delta_plus_cirt_plus_mediator",
        "Distinctiveness: ΔRT vs (ΔRT+cRT+iRT+Mediators)",
    )
    ax4.set_xlabel("ΔRT-only nearest-neighbor distinctiveness z")
    ax4.set_ylabel("(ΔRT+cRT+iRT+Mediators) nearest-neighbor distinctiveness z")

    if not plot_df.empty:
        ax5.hist(plot_df["gain_delta_plus_cirt_vs_delta_z"], bins=20, alpha=0.45, color="#9467bd", label="(Δ+c+i) - Δ")
        ax5.hist(plot_df["gain_mediator_vs_delta_z"], bins=20, alpha=0.45, color="#1f77b4", label="Mediators - Δ")
        ax5.hist(plot_df["gain_delta_plus_mediator_vs_delta_z"], bins=20, alpha=0.45, color="#d62728", label="(Δ+M) - Δ")
        ax5.hist(plot_df["gain_full_vs_delta_z"], bins=20, alpha=0.45, color="#2ca02c", label="(Δ+c+i+M) - Δ")
        ax5.axvline(0, color="0.35", linewidth=1.1)
        ax5.legend(frameon=False, fontsize=8)
    ax5.set_title("Gain Distributions (vs ΔRT only)")
    ax5.set_xlabel("Distinctiveness gain z")
    ax5.set_ylabel("Count")
    ax5.grid(axis="y", alpha=0.2, linewidth=0.5)

    method_order = [
        "delta_only",
        "delta_plus_cirt",
        "mediator_only",
        "delta_plus_mediator",
        "delta_plus_cirt_plus_mediator",
    ]
    method_labels = {
        "delta_only": "ΔRT only",
        "delta_plus_cirt": "ΔRT+cRT+iRT",
        "mediator_only": "Mediators",
        "delta_plus_mediator": "ΔRT + Mediators",
        "delta_plus_cirt_plus_mediator": "ΔRT+cRT+iRT+Mediators",
    }
    if not split_half_df.empty:
        top1_data = [
            split_half_df.loc[split_half_df["method"] == m, "top1"].dropna().to_numpy(float) for m in method_order
        ]
        top3_data = [
            split_half_df.loc[split_half_df["method"] == m, "top3"].dropna().to_numpy(float) for m in method_order
        ]
        top5_data = [
            split_half_df.loc[split_half_df["method"] == m, "top5"].dropna().to_numpy(float) for m in method_order
        ]
        ax7.boxplot(top1_data, labels=[method_labels[m] for m in method_order], showfliers=False)
        ax8.boxplot(top3_data, labels=[method_labels[m] for m in method_order], showfliers=False)
        ax9.boxplot(top5_data, labels=[method_labels[m] for m in method_order], showfliers=False)
        chance1_global = np.nanmedian(1.0 / split_half_df["n_people"].to_numpy(float))
        chance3_global = np.nanmedian(
            np.minimum(3.0, split_half_df["n_people"].to_numpy(float)) / split_half_df["n_people"].to_numpy(float)
        )
        chance5_global = np.nanmedian(
            np.minimum(5.0, split_half_df["n_people"].to_numpy(float)) / split_half_df["n_people"].to_numpy(float)
        )
        chance_color = "#4d4d4d"
        ax7.axhline(chance1_global, color=chance_color, linestyle=":", linewidth=3.0, zorder=30)
        ax8.axhline(chance3_global, color=chance_color, linestyle=":", linewidth=3.0, zorder=30)
        ax9.axhline(chance5_global, color=chance_color, linestyle=":", linewidth=3.0, zorder=30)
    else:
        ax7.text(0.5, 0.5, "Split-half unavailable", transform=ax7.transAxes, ha="center", va="center")
        ax8.text(0.5, 0.5, "Split-half unavailable", transform=ax8.transAxes, ha="center", va="center")
        ax9.text(0.5, 0.5, "Split-half unavailable", transform=ax9.transAxes, ha="center", va="center")
    ax7.set_title("Split-Half ID Accuracy (Top1)\ndotted line = chance")
    ax7.set_ylabel("Top1 accuracy")
    ax7.tick_params(axis="x", labelrotation=20)
    ax7.grid(axis="y", alpha=0.2, linewidth=0.5)

    ax8.set_title("Split-Half ID Accuracy (Top3)\ndotted line = chance")
    ax8.set_ylabel("Top3 accuracy")
    ax8.tick_params(axis="x", labelrotation=20)
    ax8.grid(axis="y", alpha=0.2, linewidth=0.5)

    ax9.set_title("Split-Half ID Accuracy (Top5)\ndotted line = chance")
    ax9.set_ylabel("Top5 accuracy")
    ax9.tick_params(axis="x", labelrotation=20)
    ax9.grid(axis="y", alpha=0.2, linewidth=0.5)

    # True-match rank CDF (split-half).
    if not split_half_rank_df.empty:
        ax6.plot([0, 1], [0, 1], color="#111111", linestyle="--", linewidth=1, label="Chance")
        for m in method_order:
            vals = split_half_rank_df.loc[split_half_rank_df["method"] == m, "rank_fraction"].dropna().to_numpy(float)
            if len(vals) == 0:
                continue
            x = np.sort(vals)
            y = np.arange(1, len(x) + 1, dtype=float) / len(x)
            ax6.plot(x, y, linewidth=2, label=method_labels[m])
        ax6.axvline(0.1, color="0.6", linestyle=":", linewidth=1)
        ax6.axvline(0.2, color="0.6", linestyle=":", linewidth=1)
        ax6.legend(frameon=False, fontsize=8)
    else:
        ax6.text(0.5, 0.5, "Split-half unavailable", transform=ax6.transAxes, ha="center", va="center")
    ax6.set_title("True-Match Rank CDF (Split-Half)")
    ax6.set_xlabel("Rank percentile of true match\n(lower is better)")
    ax6.set_ylabel("Cumulative proportion")
    ax6.set_xlim(0, 1.0)
    ax6.set_ylim(0, 1.0)
    ax6.grid(alpha=0.2, linewidth=0.5)

    fig.tight_layout()
    fig.savefig(output_png, dpi=300)
    fig.savefig(output_png.with_suffix(".pdf"), dpi=300)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    trial_df = pd.read_csv(args.trial_features_csv)
    mediators = choose_top_mediators(args.assoc_csv, args.top_k_mediators)
    session_df = build_session_profiles(
        trial_df=trial_df,
        mediators=mediators,
        min_trials_per_condition=args.min_trials_per_condition,
    )

    if args.rule_type != "all":
        trial_df = trial_df[trial_df["rule_type"] == args.rule_type].copy()
        session_df = session_df[session_df["rule_type"] == args.rule_type].copy()

    if args.first_session_only and not session_df.empty:
        session_df["session_timestamp"] = pd.to_datetime(session_df["session_timestamp"], errors="coerce")
        session_df = (
            session_df.sort_values("session_timestamp")
            .groupby("pid", as_index=False)
            .first()
        )
        keep = session_df[["pid", "session_id", "rule_type"]].drop_duplicates()
        trial_df = trial_df.merge(keep, on=["pid", "session_id", "rule_type"], how="inner")

    feature_cols = [f"delta_{m}" for m in mediators]
    session_df = session_df.dropna(subset=feature_cols + ["delta_rt_sec"]).copy()
    if session_df.empty:
        print("[WARN] No eligible session profiles for uniqueness analysis.")
        return

    # Repeat-subset metrics are useful, but the main person fingerprint plot does not require repeats.
    sess_counts = session_df.groupby("pid").size()
    keep_pids_repeat = set(sess_counts[sess_counts >= args.min_sessions_per_person].index.astype(str))
    session_df_repeat = session_df[session_df["pid"].astype(str).isin(keep_pids_repeat)].copy()

    # Session-level delta-mediator -> delta RT associations.
    assoc_rows = []
    for c in feature_cols:
        sub = session_df[[c, "delta_rt_sec"]].dropna()
        if len(sub) < 4:
            assoc_rows.append({"feature": c, "n": len(sub), "pearson_r": np.nan, "pearson_p": np.nan})
            continue
        r, p = stats.pearsonr(sub[c], sub["delta_rt_sec"])
        assoc_rows.append({"feature": c, "n": len(sub), "pearson_r": float(r), "pearson_p": float(p)})
    assoc_df = pd.DataFrame(assoc_rows).sort_values("pearson_p", na_position="last")

    # Person fingerprint table (mean session profile per person).
    person_fp = session_df.groupby("pid", as_index=False)[
        feature_cols + ["rt_congruent_sec", "rt_incongruent_sec", "delta_rt_sec"]
    ].mean()
    z = person_fp[feature_cols].apply(lambda s: (s - s.mean()) / (s.std(ddof=0) + 1e-9))
    person_fp_z = person_fp[["pid"]].copy()
    for c in feature_cols:
        person_fp_z[f"z_{c}"] = z[c]
    person_fp_z["dominant_mediator"] = z.abs().idxmax(axis=1).str.replace("^z_delta_", "", regex=True)

    # Save outputs
    session_csv = args.output_dir / "session_delta_profiles.csv"
    assoc_csv = args.output_dir / "session_delta_rt_associations_top7.csv"
    fp_csv = args.output_dir / "person_fingerprints_top7.csv"
    summary_json = args.output_dir / "person_uniqueness_summary.json"
    diag_png = args.output_dir / "person_uniqueness_diagnostics.png"
    interp_png = args.output_dir / "person_uniqueness_interpretation.png"
    distinctiveness_csv = args.output_dir / "person_identifiability_vs_rt_top7.csv"
    split_half_csv = args.output_dir / "split_half_identification_benchmarks.csv"
    split_half_rank_csv = args.output_dir / "split_half_true_rank_samples.csv"
    beyond_png = args.output_dir / "person_uniqueness_beyond_rt.png"

    session_df.to_csv(session_csv, index=False)
    assoc_df.to_csv(assoc_csv, index=False)
    person_fp_z.to_csv(fp_csv, index=False)
    distinctiveness_df = plot_interpretation(person_fp, feature_cols, interp_png, args.z_trim)
    distinctiveness_df.to_csv(distinctiveness_csv, index=False)
    split_half_df, split_half_rank_df = compute_split_half_identification(
        trial_df=trial_df,
        mediators=mediators,
        min_trials_per_condition=args.min_trials_per_condition,
        n_iters=args.split_half_iters,
        seed=args.seed,
    )
    split_half_df.to_csv(split_half_csv, index=False)
    split_half_rank_df.to_csv(split_half_rank_csv, index=False)
    plot_beyond_rt_summary(distinctiveness_df, split_half_df, split_half_rank_df, beyond_png, args.z_trim)

    idm = {"top1": np.nan, "top3": np.nan, "top5": np.nan, "top7": np.nan}
    chance = np.nan
    perm = np.array([], dtype=float)
    wb = {
        "within_mean": np.nan,
        "between_mean": np.nan,
        "within_median": np.nan,
        "between_median": np.nan,
        "mannwhitney_u": np.nan,
        "mannwhitney_p_less": np.nan,
        "n_within_pairs": 0,
        "n_between_pairs": 0,
    }
    perm_p = np.nan
    if not session_df_repeat.empty and session_df_repeat["pid"].nunique() >= 2:
        scaler = StandardScaler()
        X = session_df_repeat[feature_cols].to_numpy(float)
        X_scaled = scaler.fit_transform(X)
        labels = session_df_repeat["pid"].astype(str).to_numpy()
        dist = pairwise_distances(X_scaled, metric="cosine")

        idm = id_metrics(dist, labels)
        chance = chance_baseline(labels)
        rng = np.random.default_rng(args.seed)
        perm = permutation_top1(dist, labels, args.permutations, rng)
        wb = within_between(dist, labels)
        perm_p = float((np.sum(perm >= idm["top1"]) + 1) / (len(perm) + 1)) if len(perm) else np.nan
        plot_diagnostics(X_scaled, session_df_repeat, dist, diag_png)
    else:
        print("[WARN] Repeat-subset identification metrics skipped (need >=2 people with repeated sessions).")

    summary = {
        "analysis_rule_type": args.rule_type,
        "analysis_first_session_only": bool(args.first_session_only),
        "n_sessions_used_all": int(len(session_df)),
        "n_people_used_all": int(session_df["pid"].nunique()),
        "n_sessions_used_repeat_subset": int(len(session_df_repeat)),
        "n_people_used_repeat_subset": int(session_df_repeat["pid"].nunique()),
        "top_k_mediators": int(args.top_k_mediators),
        "selected_mediators": mediators,
        "n_people_distinctiveness_all": int(len(distinctiveness_df)),
        "distinctiveness_gain_full_vs_delta_z_median": float(np.nanmedian(distinctiveness_df["gain_full_vs_delta_z"]))
        if not distinctiveness_df.empty
        else np.nan,
        "pct_people_delta_plus_cirt_better_than_delta": float(
            np.mean(distinctiveness_df["gain_delta_plus_cirt_vs_delta_z"] > 0)
        )
        if not distinctiveness_df.empty
        else np.nan,
        "pct_people_mediator_better_than_delta": float(np.mean(distinctiveness_df["gain_mediator_vs_delta_z"] > 0))
        if not distinctiveness_df.empty
        else np.nan,
        "pct_people_delta_plus_mediator_better_than_delta": float(
            np.mean(distinctiveness_df["gain_delta_plus_mediator_vs_delta_z"] > 0)
        )
        if not distinctiveness_df.empty
        else np.nan,
        "pct_people_full_better_than_delta": float(np.mean(distinctiveness_df["gain_full_vs_delta_z"] > 0))
        if not distinctiveness_df.empty
        else np.nan,
        "split_half_iters_requested": int(args.split_half_iters),
        "split_half_iters_completed": int(split_half_df["iter"].nunique()) if not split_half_df.empty else 0,
        "split_half_top1_median_delta_only": float(
            np.nanmedian(split_half_df.loc[split_half_df["method"] == "delta_only", "top1"])
        )
        if not split_half_df.empty
        else np.nan,
        "split_half_top1_median_delta_plus_cirt": float(
            np.nanmedian(split_half_df.loc[split_half_df["method"] == "delta_plus_cirt", "top1"])
        )
        if not split_half_df.empty
        else np.nan,
        "split_half_top1_median_mediator_only": float(
            np.nanmedian(split_half_df.loc[split_half_df["method"] == "mediator_only", "top1"])
        )
        if not split_half_df.empty
        else np.nan,
        "split_half_top1_median_delta_plus_mediator": float(
            np.nanmedian(split_half_df.loc[split_half_df["method"] == "delta_plus_mediator", "top1"])
        )
        if not split_half_df.empty
        else np.nan,
        "split_half_top1_median_delta_plus_cirt_plus_mediator": float(
            np.nanmedian(split_half_df.loc[split_half_df["method"] == "delta_plus_cirt_plus_mediator", "top1"])
        )
        if not split_half_df.empty
        else np.nan,
        "identification_top1": float(idm["top1"]),
        "identification_top3": float(idm["top3"]),
        "identification_top5": float(idm["top5"]),
        "identification_top7": float(idm["top7"]),
        "chance_top1_mean": float(chance),
        "perm_top1_mean": float(np.mean(perm)) if len(perm) else np.nan,
        "perm_top1_std": float(np.std(perm)) if len(perm) else np.nan,
        "perm_top1_p_ge_observed": float(perm_p),
        "within_between": wb,
    }
    with summary_json.open("w") as f:
        json.dump(summary, f, indent=2)

    print(
        f"[INFO] Analysis scope: rule_type={args.rule_type}, first_session_only={args.first_session_only}"
    )
    print(f"[INFO] Sessions used (all): {len(session_df)}")
    print(f"[INFO] People used (all): {session_df['pid'].nunique()}")
    print(f"[INFO] Sessions used (repeat subset): {len(session_df_repeat)}")
    print(f"[INFO] People used (repeat subset): {session_df_repeat['pid'].nunique()}")
    print(f"[INFO] Selected mediators: {mediators}")
    print(
        f"[INFO] Distinctiveness panel kept {int(distinctiveness_df['kept_in_distinctiveness_panel'].sum())}"
        f"/{len(distinctiveness_df)} people after |z|<={args.z_trim:g} trim."
    )
    if not distinctiveness_df.empty:
        print(
            "[INFO] Beyond ΔRT (repeat-free): "
            f"(Δ+c+i)>Δ for {100*np.mean(distinctiveness_df['gain_delta_plus_cirt_vs_delta_z'] > 0):.1f}% people; "
            f"M>Δ for {100*np.mean(distinctiveness_df['gain_mediator_vs_delta_z'] > 0):.1f}% people; "
            f"(Δ+M)>Δ for {100*np.mean(distinctiveness_df['gain_delta_plus_mediator_vs_delta_z'] > 0):.1f}% people; "
            f"(Δ+c+i+M)>Δ for {100*np.mean(distinctiveness_df['gain_full_vs_delta_z'] > 0):.1f}% people."
        )
    if not split_half_df.empty:
        d1 = np.nanmedian(split_half_df.loc[split_half_df["method"] == "delta_only", "top1"])
        dci1 = np.nanmedian(split_half_df.loc[split_half_df["method"] == "delta_plus_cirt", "top1"])
        med1 = np.nanmedian(split_half_df.loc[split_half_df["method"] == "mediator_only", "top1"])
        dm1 = np.nanmedian(split_half_df.loc[split_half_df["method"] == "delta_plus_mediator", "top1"])
        full1 = np.nanmedian(split_half_df.loc[split_half_df["method"] == "delta_plus_cirt_plus_mediator", "top1"])
        print(
            "[INFO] Split-half Top1 medians: "
            f"Δ={d1:.3f}, Δ+c+i={dci1:.3f}, M={med1:.3f}, Δ+M={dm1:.3f}, Δ+c+i+M={full1:.3f}"
        )
    if np.isfinite(idm["top1"]):
        print(
            f"[INFO] Identification (repeat subset): top1={idm['top1']:.3f}, top3={idm['top3']:.3f}, "
            f"top5={idm['top5']:.3f}, top7={idm['top7']:.3f}; chance~{chance:.3f}, perm_p={summary['perm_top1_p_ge_observed']:.4f}"
        )
        print(
            f"[INFO] Distances (repeat subset): within_mean={wb['within_mean']:.3f}, "
            f"between_mean={wb['between_mean']:.3f}, MW p={wb['mannwhitney_p_less']:.3g}"
        )
    else:
        print("[INFO] Identification (repeat subset): not available with current repeat coverage.")
    print(f"[INFO] Wrote: {session_csv}")
    print(f"[INFO] Wrote: {assoc_csv}")
    print(f"[INFO] Wrote: {fp_csv}")
    print(f"[INFO] Wrote: {distinctiveness_csv}")
    print(f"[INFO] Wrote: {split_half_csv}")
    print(f"[INFO] Wrote: {split_half_rank_csv}")
    print(f"[INFO] Wrote: {summary_json}")
    if diag_png.exists():
        print(f"[INFO] Wrote: {diag_png}")
        print(f"[INFO] Wrote: {diag_png.with_suffix('.pdf')}")
    print(f"[INFO] Wrote: {interp_png}")
    print(f"[INFO] Wrote: {interp_png.with_suffix('.pdf')}")
    print(f"[INFO] Wrote: {beyond_png}")
    print(f"[INFO] Wrote: {beyond_png.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
