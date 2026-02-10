#!/usr/bin/env python3
"""
SupplementaryAnalysis.py

Compute supplementary analyses S1-S6 using only participants with rows in the
demographics table. This script reuses logic from Fig5-Fig10 to match the
manuscript pipelines and writes a JSON summary plus a filled-in text draft.
"""

import contextlib
import importlib.util
import io
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

try:
    import pingouin as pg
except Exception:  # pragma: no cover - optional dependency in some environments
    pg = None

# -----------------------------------------------------------------------------
# Paths and globals
# -----------------------------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

DEMOGRAPHICS_PATH = project_root / "data" / "demographics" / "MCEEG Demographics - 1-14-26.csv"
DEMOGRAPHICS_PID_COL = "MC-EEG"
CONFIG_PATH = project_root / "cleaning_config.json"

OUTPUT_DIR = project_root / "manuscript-1-figures" / "Supplementary"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FIG_DIR = project_root / "src" / "manuscript-1-figure-scripts"

NIH_RT_TASKS = [
    "Pattern Comparison Processing Speed",
    "Dimensional Change Card Sort",
    "Flanker Inhibitory Control and Attention",
]
MC_RT_TASKS = [
    "NETHER_KNIGHT",
    "DOOR_DECIPHER",
    "BARNYARD_BLAST",
]
LSWM_TASK = "List Sorting Working Memory"
BM_TASK = "BUILD_MASTER"
NIH_PARITY_TASKS = NIH_RT_TASKS + [LSWM_TASK]
PD_PARITY_TASKS = MC_RT_TASKS + [BM_TASK]
PAIR_LABELS = [
    ("Pattern Comparison Processing Speed", "NETHER_KNIGHT", "PCPS-Nether Knight"),
    ("Dimensional Change Card Sort", "DOOR_DECIPHER", "DCCS-Door Decipher"),
    ("Flanker Inhibitory Control and Attention", "BARNYARD_BLAST", "FICA-Barnyard Blast"),
]

BUILD_MODES = ["D2_3COLOR"]
# Evaluation window for task-completion timing, measured from first relevant session.
EVAL_WINDOW_HOURS = 48.0
TRIAL_CAP = 50
TRIAL_COUNT_OUTLIER_IQR_MULTIPLIER = 3.0


@contextlib.contextmanager
def suppress_output():
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        yield


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_demographics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df[DEMOGRAPHICS_PID_COL] = df[DEMOGRAPHICS_PID_COL].astype(str).str.strip()
    return df


def filter_manager_to_demographics(manager, demo_df: pd.DataFrame) -> set:
    allowed = set(demo_df[DEMOGRAPHICS_PID_COL])
    manager.players = {pid: player for pid, player in manager.players.items() if pid in allowed}
    return allowed


def format_float(val: float, _decimals: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    val = float(val)
    if val == 0:
        return "0"
    return f"{val:.2g}"


def format_int(val: int) -> str:
    if val is None:
        return "NA"
    return f"{int(val)}"


def format_pct(n: int, total: int) -> str:
    if total == 0:
        return "NA"
    return f"{round((n / total) * 100):d}"


def format_p(p_val: float) -> str:
    if p_val is None or (isinstance(p_val, float) and np.isnan(p_val)):
        return "NA"
    if p_val < 0.001:
        return f"{p_val:.1e}"
    return f"{p_val:.2g}"


def format_ordinal(val: float) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    n_val = int(round(val))
    if 10 <= (n_val % 100) <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n_val % 10, "th")
    return f"{n_val}{suffix}"


def residualize(series: pd.Series, covariates: pd.DataFrame) -> np.ndarray:
    X = sm.add_constant(covariates, has_constant="add")
    model = sm.OLS(series, X, missing="drop").fit()
    return model.resid


def partial_corr(df: pd.DataFrame, x_col: str, y_col: str, covar_cols: List[str]) -> Dict[str, float]:
    sub = df[[x_col, y_col] + covar_cols].dropna()
    n_val = len(sub)
    if n_val < 3:
        return {"r": np.nan, "p": np.nan, "n": n_val}
    x_resid = residualize(sub[x_col], sub[covar_cols])
    y_resid = residualize(sub[y_col], sub[covar_cols])
    r_val, p_val = stats.pearsonr(x_resid, y_resid)
    return {"r": float(r_val), "p": float(p_val), "n": n_val}


def pearson_corr(df: pd.DataFrame, x_col: str, y_col: str) -> Dict[str, float]:
    sub = df[[x_col, y_col]].dropna()
    n_val = len(sub)
    if n_val < 3:
        return {"r": np.nan, "p": np.nan, "n": n_val}
    r_val, p_val = stats.pearsonr(sub[x_col], sub[y_col])
    return {"r": float(r_val), "p": float(p_val), "n": n_val}


def power_for_corr(r_val: float, n_val: int, alpha: float = 0.05) -> float:
    if n_val < 4 or r_val is None or np.isnan(r_val) or abs(r_val) >= 1:
        return np.nan
    df = n_val - 2
    t_crit = stats.t.ppf(1 - alpha / 2, df)
    ncp = r_val * np.sqrt(df / (1 - r_val ** 2))
    power = stats.nct.sf(t_crit, df, ncp) + stats.nct.cdf(-t_crit, df, ncp)
    return float(power)


def required_n_for_corr(r_val: float, power: float = 0.8, alpha: float = 0.05, max_n: int = 1000) -> int:
    for n_val in range(4, max_n + 1):
        if power_for_corr(r_val, n_val, alpha=alpha) >= power:
            return n_val
    return max_n


def bayes_factor_pearson(r_val: float, n_val: int) -> float:
    if pg is None or n_val < 3 or r_val is None or np.isnan(r_val):
        return np.nan
    try:
        return float(pg.bayesfactor_pearson(r_val, n_val))
    except Exception:
        return np.nan


def range_non_nan(values: List[float]) -> Tuple[float, float]:
    cleaned = [v for v in values if v is not None and not np.isnan(v)]
    if not cleaned:
        return (np.nan, np.nan)
    return (min(cleaned), max(cleaned))


def add_epilepsy_med_columns(df: pd.DataFrame, demo_df: pd.DataFrame) -> pd.DataFrame:
    demo_cols = demo_df[[DEMOGRAPHICS_PID_COL, "epilepsy status", "med status"]].copy()
    demo_cols.rename(
        columns={
            DEMOGRAPHICS_PID_COL: "PID",
            "epilepsy status": "epilepsy_status",
            "med status": "med_status",
        },
        inplace=True,
    )
    demo_cols["epilepsy_status"] = demo_cols["epilepsy_status"].astype(int)
    demo_cols["med_status"] = (
        demo_cols["med_status"].astype(str).str.strip().str.lower().map({"on": 1, "off": 0})
    )
    return df.merge(demo_cols, on="PID", how="left")


def add_experience_columns(df: pd.DataFrame, demo_df: pd.DataFrame) -> pd.DataFrame:
    demo_cols = demo_df[[DEMOGRAPHICS_PID_COL, "minecraft knowledge", "hours per week"]].copy()
    demo_cols.rename(
        columns={
            DEMOGRAPHICS_PID_COL: "PID",
            "minecraft knowledge": "mc_knowledge",
            "hours per week": "mc_hours",
        },
        inplace=True,
    )
    return df.merge(demo_cols, on="PID", how="left")


def compute_demographics_summary(demo_df: pd.DataFrame, cohort_pids: Optional[set]) -> Dict[str, Dict[str, float]]:
    summary: Dict[str, Dict[str, float]] = {}

    df = demo_df
    if cohort_pids is not None:
        df = df[df[DEMOGRAPHICS_PID_COL].isin(cohort_pids)].copy()

    ages = df["age"].dropna().astype(float)
    summary["age"] = {
        "min": float(ages.min()),
        "max": float(ages.max()),
        "mean": float(ages.mean()),
        "sd": float(ages.std(ddof=1)),
    }

    sex = df["sex"].astype(str).str.strip().str.upper()
    female_n = int((sex == "F").sum())
    male_n = int((sex == "M").sum())
    summary["sex"] = {"female_n": female_n, "male_n": male_n}

    epilepsy_n = int((df["epilepsy status"] == 1).sum())
    summary["epilepsy"] = {"n": epilepsy_n}

    epilepsy_df = df[df["epilepsy status"] == 1]
    medicated_n = int((epilepsy_df["med status"].astype(str).str.lower() == "on").sum())
    summary["medicated"] = {"n": medicated_n, "denom": epilepsy_n}

    # Epilepsy subtype classification aligned to manuscript buckets.
    def classify_type(val: str) -> str:
        if pd.isna(val):
            return "unknown"
        v = str(val).strip().lower()
        if v == "unspecified":
            return "unspecified"
        if v in {"intractable", "intractable;vns"}:
            return "intractable"
        if v == "generalized":
            return "generalized"
        return "other"

    type_counts = {
        k: int(v)
        for k, v in (
            epilepsy_df["type"]
            .dropna()
            .apply(classify_type)
            .value_counts()
            .to_dict()
        ).items()
    }
    summary["epilepsy_types"] = type_counts

    def count_dx(tag: str) -> int:
        vals = df["associated dx"].dropna().astype(str).str.lower()
        return int(vals.str.contains(tag).sum())

    summary["comorbidities"] = {
        "adhd": count_dx("adhd"),
        "migraine": count_dx("migraine"),
        "autism": count_dx("autism"),
    }

    # Experience stats optionally restricted to cohort_pids
    exp_df = df

    hours_raw = exp_df["hours per week"].dropna()
    summary["minecraft_10plus_n"] = int(pd.to_numeric(hours_raw, errors="coerce").ge(10).sum())

    knowledge = exp_df["minecraft knowledge"].dropna().astype(float)
    hours = exp_df["hours per week"].dropna().astype(float)
    summary["minecraft_knowledge"] = {
        "n": int(knowledge.shape[0]),
        "mean": float(knowledge.mean()) if len(knowledge) else np.nan,
        "sd": float(knowledge.std(ddof=1)) if len(knowledge) else np.nan,
        "min": float(knowledge.min()) if len(knowledge) else np.nan,
        "max": float(knowledge.max()) if len(knowledge) else np.nan,
    }
    summary["minecraft_hours"] = {
        "n": int(hours.shape[0]),
        "mean": float(hours.mean()) if len(hours) else np.nan,
        "sd": float(hours.std(ddof=1)) if len(hours) else np.nan,
        "min": float(hours.min()) if len(hours) else np.nan,
        "max": float(hours.max()) if len(hours) else np.nan,
    }

    nights = df["nights in hosptial on EEG"].dropna().astype(float)
    summary["hospital_stay"] = {
        "min": float(nights.min()),
        "max": float(nights.max()),
        "median": float(nights.median()),
        "mean": float(nights.mean()),
        "sd": float(nights.std(ddof=1)),
    }

    seizure_n = int((df["sz during EEG"].astype(str).str.upper() == "Y").sum())
    summary["seizure"] = {"n": seizure_n}

    return summary


def summarize_demographics_for_pids(demo_df: pd.DataFrame, pids: set) -> Dict[str, float]:
    if not pids:
        return {
            "n": 0,
            "age_min": np.nan,
            "age_max": np.nan,
            "age_mean": np.nan,
            "age_sd": np.nan,
            "female": 0,
            "male": 0,
            "epilepsy_n": 0,
            "med_on_n": 0,
        }
    sub = demo_df[demo_df[DEMOGRAPHICS_PID_COL].isin(pids)].copy()
    n_val = len(sub)
    ages = pd.to_numeric(sub["age"], errors="coerce").dropna()
    age_min = float(ages.min()) if len(ages) else np.nan
    age_max = float(ages.max()) if len(ages) else np.nan
    age_mean = float(ages.mean()) if len(ages) else np.nan
    age_sd = float(ages.std(ddof=1)) if len(ages) > 1 else np.nan
    sex = sub["sex"].astype(str).str.strip().str.upper()
    female = int((sex == "F").sum())
    male = int((sex == "M").sum())
    epilepsy = pd.to_numeric(sub["epilepsy status"], errors="coerce").fillna(0)
    epilepsy_n = int((epilepsy == 1).sum())
    med = sub["med status"].astype(str).str.strip().str.lower()
    med_on_n = int((med == "on").sum())
    return {
        "n": n_val,
        "age_min": age_min,
        "age_max": age_max,
        "age_mean": age_mean,
        "age_sd": age_sd,
        "female": female,
        "male": male,
        "epilepsy_n": epilepsy_n,
        "med_on_n": med_on_n,
    }


def summarize_trial_counts(counts: List[int], prefix: str) -> Dict[str, float]:
    if not counts:
        return {
            f"{prefix}_trial_mean": np.nan,
            f"{prefix}_trial_min": np.nan,
            f"{prefix}_trial_max": np.nan,
            f"{prefix}_trial_sd": np.nan,
        }
    values = np.array(counts, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) >= 4:
        q1, q3 = np.percentile(values, [25, 75])
        iqr = q3 - q1
        if iqr > 0:
            lower = q1 - TRIAL_COUNT_OUTLIER_IQR_MULTIPLIER * iqr
            upper = q3 + TRIAL_COUNT_OUTLIER_IQR_MULTIPLIER * iqr
            values = values[(values >= lower) & (values <= upper)]
    if len(values) == 0:
        return {
            f"{prefix}_trial_mean": np.nan,
            f"{prefix}_trial_min": np.nan,
            f"{prefix}_trial_max": np.nan,
            f"{prefix}_trial_sd": np.nan,
        }
    return {
        f"{prefix}_trial_mean": float(np.mean(values)),
        f"{prefix}_trial_min": float(np.min(values)),
        f"{prefix}_trial_max": float(np.max(values)),
        f"{prefix}_trial_sd": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
    }


def compute_trial_counts_by_game(
    manager,
    config: Dict[str, float],
    fig_module,
    games: List[str],
    first_session_only: Optional[bool] = None,
) -> Dict[str, Dict[str, int]]:
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)
    if first_session_only is None:
        first_session_only = bool(getattr(fig_module, "USE_FIRST_SESSION_ONLY", False))

    with suppress_output():
        thresholds = fig_module.compute_thresholds_for_games(
            manager,
            games,
            max_excessive_rt=max_excessive_rt,
            mad_multiplier=trial_mad_multiplier,
        )

    counts_by_game: Dict[str, Dict[str, int]] = {g: {} for g in games}

    if not first_session_only:
        for pid in manager.players.keys():
            for game in games:
                threshold = thresholds.get(game)
                if threshold is None:
                    continue
                with suppress_output():
                    _final, total_raw, kept_count, _total_sessions, _lost = fig_module.filter_player_game_sessions(
                        manager,
                        pid,
                        game,
                        threshold,
                        max_outlier_pct,
                        max_excessive_rt,
                    )
                if kept_count and kept_count > 0:
                    counts_by_game[game][str(pid)] = int(kept_count)
                elif total_raw and total_raw > 0:
                    counts_by_game[game][str(pid)] = 0
        return counts_by_game

    for pid, player in manager.players.items():
        for game in games:
            threshold = thresholds.get(game)
            if threshold is None:
                continue
            game_data = player.get_game(game)
            if not game_data or not game_data.sessions:
                continue

            target_rule_type = None
            if game == "NETHER_KNIGHT" and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                sessions_sorted = sorted(game_data.sessions.values(), key=fig_module._session_sort_key)
                for session in sessions_sorted:
                    target_rule_type = fig_module._get_nether_knight_rule_type(session)
                    if target_rule_type is not None:
                        break

            sessions_sorted = sorted(game_data.sessions.values(), key=fig_module._session_sort_key)
            for session in sessions_sorted:
                session_rts_raw = []
                for t in session.trials:
                    if target_rule_type is not None:
                        trial_rule = t.additional_info.get("info", {}).get("rule_type")
                        if trial_rule != target_rule_type:
                            continue
                    rt_val = fig_module._extract_trial_rt(t)
                    if np.isfinite(rt_val) and rt_val > 0:
                        session_rts_raw.append(rt_val)

                if len(session_rts_raw) == 0:
                    continue

                excessive_outliers = [rt for rt in session_rts_raw if rt > max_excessive_rt]
                excessive_outlier_pct = (len(excessive_outliers) / len(session_rts_raw) * 100) if session_rts_raw else 0
                if excessive_outlier_pct > max_outlier_pct:
                    continue
                session_rts_after_excessive = [rt for rt in session_rts_raw if rt <= max_excessive_rt]
                if len(session_rts_after_excessive) == 0:
                    continue

                if threshold is not None and threshold > 0:
                    threshold_outliers = [rt for rt in session_rts_after_excessive if rt > threshold]
                    threshold_outlier_pct = (len(threshold_outliers) / len(session_rts_after_excessive) * 100)
                else:
                    threshold_outlier_pct = 0
                if threshold_outlier_pct > max_outlier_pct:
                    continue

                session_rts_final = [rt for rt in session_rts_after_excessive if rt <= threshold]
                if len(session_rts_final) == 0:
                    continue

                counts_by_game[game][str(pid)] = int(len(session_rts_final))
                break

    return counts_by_game


def collect_test_retest_trial_counts(
    manager,
    config: Dict[str, float],
    fig_module,
    first_pair_only: Optional[bool] = None,
) -> Dict[str, Dict[str, int]]:
    games = ["NETHER_KNIGHT", "DOOR_DECIPHER", "BARNYARD_BLAST"]
    if first_pair_only is None:
        first_pair_only = bool(getattr(fig_module, "USE_FIRST_SESSION_PAIR_ONLY", False))
    with suppress_output():
        game_thresholds = fig_module.compute_thresholds_for_games(
            manager,
            games,
            max_excessive_rt=config["max_excessive_rt"],
            mad_multiplier=config["trial_mad_multiplier"],
        )

    def filter_session_trials(session, threshold, rule_type=None) -> Optional[List[float]]:
        session_rts = []
        for t in session.trials:
            if rule_type is not None and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                trial_rule = t.additional_info.get("info", {}).get("rule_type")
                if trial_rule != rule_type:
                    continue
            rt_val = fig_module._extract_trial_rt(t)
            if np.isfinite(rt_val) and rt_val > 0 and rt_val <= config["max_excessive_rt"]:
                session_rts.append(rt_val)
        if len(session_rts) < config["min_samples"]:
            return None
        outliers = [rt for rt in session_rts if rt > threshold]
        outlier_pct = (len(outliers) / len(session_rts)) * 100 if session_rts else 0
        if outlier_pct > config["max_outlier_pct"]:
            return None
        session_rts_final = [rt for rt in session_rts if rt <= threshold]
        if len(session_rts_final) < config["min_samples"]:
            return None
        return session_rts_final

    counts_by_game: Dict[str, Dict[str, int]] = {g: {} for g in games}
    selected_pids = {g: set() for g in games}
    for pid, player in manager.players.items():
        for game in games:
            if pid in selected_pids[game]:
                continue
            game_data = player.get_game(game)
            if game_data is None:
                continue

            completed_only = [
                s for s in game_data.sessions.values()
                if s.metadata.get("finished", False)
                and fig_module.count_valid_trials(s, config) >= config["min_samples"]
            ]
            completed_only.sort(key=fig_module._session_sort_key)
            session_pairs = fig_module._select_session_pairs(
                completed_only, game, first_pair_only=first_pair_only
            )

            if not session_pairs:
                all_sess = [
                    s for s in game_data.sessions.values()
                    if fig_module.count_valid_trials(s, config) >= config["min_samples"]
                ]
                all_sess.sort(key=fig_module._session_sort_key)
                session_pairs = fig_module._select_session_pairs(
                    all_sess, game, first_pair_only=first_pair_only
                )
                if not session_pairs:
                    continue

            threshold = game_thresholds.get(game)
            if threshold is None:
                continue

            for session_1, session_2, selected_rule_type in session_pairs:
                s1 = filter_session_trials(session_1, threshold, rule_type=selected_rule_type)
                s2 = filter_session_trials(session_2, threshold, rule_type=selected_rule_type)
                if s1 is None or s2 is None:
                    continue
                counts_by_game[game][str(pid)] = int(len(s1) + len(s2))
                selected_pids[game].add(pid)
                break
    return counts_by_game


def _bm_trial_count_for_session(player_data, bm_mode: str, session_id: str) -> Optional[int]:
    bm_game = player_data.get_game("BUILD_MASTER")
    if not bm_game:
        return None
    sess = bm_game.sessions.get(session_id)
    if not sess:
        return None
    relevant = [
        t for t in sess.trials
        if t.additional_info.get("game_mode") == bm_mode
    ]
    count = 0
    for att in relevant:
        if att.difficulty is None:
            continue
        count += 1
    return count if count > 0 else None


def _first_lswm_trial_count(player_data, fig10_module, session_map, list_number: int) -> Optional[int]:
    lswm_game = player_data.get_game("List Sorting Working Memory")
    if not lswm_game:
        return None
    prefix = f"LSWM_{list_number}List_"
    pid = player_data.pid
    best_count = None
    best_val = 999999
    for sid, sess in lswm_game.sessions.items():
        relevant = []
        for t in sess.trials:
            item_id = t.additional_info.get("ItemID", "")
            if prefix in item_id:
                relevant.append(t)
        diff_map = {}
        for att in relevant:
            d = att.difficulty
            if d is None:
                continue
            if d not in diff_map:
                diff_map[d] = {"successes": 0, "trials": 0}
            diff_map[d]["trials"] += 1
            if att.success:
                diff_map[d]["successes"] += 1
        res = fig10_module.fit_lswm_session(sid, diff_map)
        if not res:
            continue
        session_num = session_map.get(pid, {}).get(sid, 999999)
        count = sum(v["trials"] for v in diff_map.values())
        if session_num < best_val:
            best_val = session_num
            best_count = count
    return best_count if best_count and best_count > 0 else None


def compute_bm_lswm_trial_counts(manager, fig10_module) -> Dict[str, Dict[int, Dict[str, int]]]:
    session_map = fig10_module.build_session_mapping(manager)
    bm_counts_by_form: Dict[int, Dict[str, int]] = {1: {}, 2: {}}
    lswm_counts_by_form: Dict[int, Dict[str, int]] = {1: {}, 2: {}}
    for pid, player_data in manager.players.items():
        bm_count = None
        for bm_mode in BUILD_MODES:
            bm_fit = fig10_module.get_first_bm_fit(player_data, bm_mode, session_map)
            if not bm_fit:
                continue
            bm_count = _bm_trial_count_for_session(player_data, bm_mode, bm_fit["session_id"])
            if bm_count is not None:
                break
        if bm_count is None:
            continue
        for form in [1, 2]:
            lswm_count = _first_lswm_trial_count(player_data, fig10_module, session_map, form)
            if lswm_count is None:
                continue
            bm_counts_by_form[form][str(pid)] = int(bm_count)
            lswm_counts_by_form[form][str(pid)] = int(lswm_count)
    return {"pd": bm_counts_by_form, "nih": lswm_counts_by_form}


def game_label(game_name: str) -> str:
    if not game_name:
        return game_name
    return " ".join(word.capitalize() for word in game_name.split("_"))


def build_panel_demographics_table(
    demo_df: pd.DataFrame,
    df_wide_rt: pd.DataFrame,
    df_wide_grt: pd.DataFrame,
    test_retest_rt: Dict[str, pd.DataFrame],
    test_retest_grt: Dict[str, pd.DataFrame],
    bm_lswm_df: pd.DataFrame,
    trial_counts_rt: Dict[str, Dict[str, int]],
    trial_counts_grt: Dict[str, Dict[str, int]],
    retest_trial_counts_rt: Dict[str, Dict[str, int]],
    retest_trial_counts_grt: Dict[str, Dict[str, int]],
    bm_lswm_trial_counts: Dict[int, Dict[str, int]],
) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []

    # Fig6: NIH RT vs PixelDOPA RT
    for nih_task, mc_task, label in PAIR_LABELS:
        x_col = f"{nih_task}_RT"
        y_col = f"{mc_task}_RT"
        sub_df = df_wide_rt.dropna(subset=[x_col, y_col]).copy()
        stats_row = summarize_demographics_for_pids(
            demo_df, set(sub_df["PID"].astype(str))
        )
        pd_counts = []
        nih_counts = []
        for pid in sub_df["PID"].astype(str):
            c_nih = trial_counts_rt.get(nih_task, {}).get(pid)
            c_pd = trial_counts_rt.get(mc_task, {}).get(pid)
            if c_nih is None or c_pd is None:
                continue
            nih_counts.append(c_nih)
            pd_counts.append(c_pd)
        nih_stats = summarize_trial_counts(nih_counts, "nih")
        pd_stats = summarize_trial_counts(pd_counts, "pd")
        rows.append({"figure": "Fig6", "panel": label, **stats_row, **nih_stats, **pd_stats})

    # Fig7: NIH gRT vs PixelDOPA gRT
    for nih_task, mc_task, label in PAIR_LABELS:
        x_col = f"{nih_task}_RT"
        y_col = f"{mc_task}_RT"
        sub_df = df_wide_grt.dropna(subset=[x_col, y_col]).copy()
        stats_row = summarize_demographics_for_pids(
            demo_df, set(sub_df["PID"].astype(str))
        )
        pd_counts = []
        nih_counts = []
        for pid in sub_df["PID"].astype(str):
            c_nih = trial_counts_grt.get(nih_task, {}).get(pid)
            c_pd = trial_counts_grt.get(mc_task, {}).get(pid)
            if c_nih is None or c_pd is None:
                continue
            nih_counts.append(c_nih)
            pd_counts.append(c_pd)
        nih_stats = summarize_trial_counts(nih_counts, "nih")
        pd_stats = summarize_trial_counts(pd_counts, "pd")
        rows.append({"figure": "Fig7", "panel": label, **stats_row, **nih_stats, **pd_stats})

    # Fig9: Test-retest RT per game
    for game in MC_RT_TASKS:
        df_game = test_retest_rt.get(game, pd.DataFrame())
        stats_row = summarize_demographics_for_pids(demo_df, set(df_game.get("PID", [])))
        pd_counts = list(retest_trial_counts_rt.get(game, {}).values())
        pd_stats = summarize_trial_counts(pd_counts, "pd")
        nih_stats = summarize_trial_counts([], "nih")
        rows.append({"figure": "Fig9", "panel": game_label(game), **stats_row, **nih_stats, **pd_stats})

    # Fig10: Test-retest gRT per game
    for game in MC_RT_TASKS:
        df_game = test_retest_grt.get(game, pd.DataFrame())
        stats_row = summarize_demographics_for_pids(demo_df, set(df_game.get("PID", [])))
        pd_counts = list(retest_trial_counts_grt.get(game, {}).values())
        pd_stats = summarize_trial_counts(pd_counts, "pd")
        nih_stats = summarize_trial_counts([], "nih")
        rows.append({"figure": "Fig10", "panel": game_label(game), **stats_row, **nih_stats, **pd_stats})

    # Fig8: Build Master vs LSWM (per form)
    if not bm_lswm_df.empty:
        for bm_mode in sorted(bm_lswm_df["BM_Mode"].unique()):
            sub_mode = bm_lswm_df[bm_lswm_df["BM_Mode"] == bm_mode]
            for form in sorted(sub_mode["LSWM_Form"].unique()):
                sub = sub_mode[sub_mode["LSWM_Form"] == form]
                panel = f"{bm_mode} x LSWM Form {int(form)}"
                stats_row = summarize_demographics_for_pids(
                    demo_df, set(sub["PID"].astype(str))
                )
                bm_counts = list(bm_lswm_trial_counts.get("pd", {}).get(int(form), {}).values())
                lswm_counts = list(bm_lswm_trial_counts.get("nih", {}).get(int(form), {}).values())
                pd_stats = summarize_trial_counts(bm_counts, "pd")
                nih_stats = summarize_trial_counts(lswm_counts, "nih")
                rows.append({"figure": "Fig8", "panel": panel, **stats_row, **nih_stats, **pd_stats})
    else:
        for form in [1, 2]:
            panel = f"{BUILD_MODES[0]} x LSWM Form {form}"
            rows.append(
                {
                    "figure": "Fig8",
                    "panel": panel,
                    "n": 0,
                    "age_min": np.nan,
                    "age_max": np.nan,
                    "age_mean": np.nan,
                    "female": 0,
                    "male": 0,
                    "nih_trial_mean": np.nan,
                    "nih_trial_min": np.nan,
                    "nih_trial_max": np.nan,
                    "pd_trial_mean": np.nan,
                    "pd_trial_min": np.nan,
                    "pd_trial_max": np.nan,
                }
            )

    return rows


def format_range(min_val, max_val) -> str:
    if pd.isna(min_val) or pd.isna(max_val):
        return "NA"
    return f"{int(min_val)}-{int(max_val)}"


def format_figure_label(fig: str) -> str:
    if fig.startswith("Fig") and fig[3:].isdigit():
        return f"Fig {fig[3:]}"
    return fig


def format_panel_label(fig: str, panel: str) -> str:
    if fig in {"Fig6", "Fig7"}:
        pair_map = {
            "PCPS-Nether Knight": "PCPS - Nether Knight",
            "DCCS-Door Decipher": "DCCS - Door Decipher",
            "FICA-Barnyard Blast": "FICA - Barnyard Blast",
        }
        return pair_map.get(panel, panel.replace("_", " "))
    if fig in {"Fig9", "Fig10"}:
        return panel.replace("_", " ")
    if fig == "Fig8":
        if " x " in panel:
            bm_mode, rest = panel.split(" x ", 1)
            if bm_mode == "D2_3COLOR":
                bm_label = "D2 3 Color"
            else:
                bm_label = bm_mode.replace("_", " ").title()
            return f"{bm_label} x {rest.replace('_', ' ')}"
        return panel.replace("_", " ")
    return panel.replace("_", " ")


def build_parity_wide_df(manager, config: Dict[str, float], fig_module) -> pd.DataFrame:
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    mean_mad_multiplier = config.get("mean_mad_multiplier", 3.0)
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)
    remove_final_outlier_participants = config.get("remove_final_outlier_participants", True)

    combined_df = fig_module.build_combined_df_from_manager(manager, filter_game_names=None)
    all_games = NIH_RT_TASKS + MC_RT_TASKS
    with suppress_output():
        df_allgames_rt, _summary_df = fig_module.filter_rt_all_games_once(
            manager=manager,
            combined_df=combined_df,
            games=all_games,
            mad_multiplier=trial_mad_multiplier,
            max_excessive_rt=max_excessive_rt,
            max_outlier_pct=max_outlier_pct,
        )
    df_allgames_acc = fig_module.build_accuracy_wide_table(combined_df=combined_df, games=all_games)
    df_wide_all = pd.merge(df_allgames_rt, df_allgames_acc, on="PID", how="inner")
    if remove_final_outlier_participants:
        df_wide_all = fig_module.do_final_value_exclusion(df_wide_all, mad_multiplier=mean_mad_multiplier)
    return df_wide_all


def build_parity_wide_df_capped(
    manager,
    config: Dict[str, float],
    fig_module,
    trial_cap: int,
) -> pd.DataFrame:
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    mean_mad_multiplier = config.get("mean_mad_multiplier", 3.0)
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)
    remove_final_outlier_participants = config.get("remove_final_outlier_participants", True)

    combined_df = fig_module.build_combined_df_from_manager(manager, filter_game_names=None)
    all_games = NIH_RT_TASKS + MC_RT_TASKS
    with suppress_output():
        thresholds = fig_module.compute_thresholds_for_games(
            manager,
            all_games,
            max_excessive_rt=max_excessive_rt,
            mad_multiplier=trial_mad_multiplier,
        )

    df_dict = {pid: {} for pid in combined_df["PID"].unique()}
    for game in all_games:
        threshold = thresholds.get(game)
        if threshold is None:
            continue
        for pid in df_dict.keys():
            with suppress_output():
                final_rts, _total_raw, _kept_count, _total_sessions, _lost = fig_module.filter_player_game_sessions(
                    manager,
                    pid,
                    game,
                    threshold,
                    max_outlier_pct,
                    max_excessive_rt,
                )
            if final_rts and len(final_rts) > trial_cap:
                final_rts = final_rts[:trial_cap]
            df_dict[pid][f"{game}_RT"] = (
                float(np.nanmean(final_rts)) if final_rts and len(final_rts) > 0 else np.nan
            )

    columns = ["PID"] + [f"{g}_RT" for g in all_games]
    rows = []
    for pid, val_map in df_dict.items():
        row = {"PID": pid}
        for c in columns[1:]:
            row[c] = val_map.get(c, np.nan)
        rows.append(row)
    df_wide_all = pd.DataFrame(rows, columns=columns)

    if remove_final_outlier_participants:
        df_wide_all = fig_module.do_final_value_exclusion(
            df_wide_all, mad_multiplier=mean_mad_multiplier
        )
    return df_wide_all


def build_parity_wide_df_first_session(
    manager,
    config: Dict[str, float],
    fig_module,
) -> pd.DataFrame:
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)

    all_games = NIH_RT_TASKS + MC_RT_TASKS
    with suppress_output():
        thresholds = fig_module.compute_thresholds_for_games(
            manager=manager,
            games=all_games,
            max_excessive_rt=max_excessive_rt,
            mad_multiplier=trial_mad_multiplier,
        )

    rows = []
    for pid, player in manager.players.items():
        row = {"PID": pid}
        for game_name in all_games:
            game = player.get_game(game_name)
            if not game or not game.sessions:
                row[f"{game_name}_RT"] = np.nan
                continue

            target_rule_type = None
            if game_name == "NETHER_KNIGHT" and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                sessions_sorted = sorted(game.sessions.values(), key=fig_module._session_sort_key)
                for session in sessions_sorted:
                    target_rule_type = fig_module._get_nether_knight_rule_type(session)
                    if target_rule_type is not None:
                        break

            threshold = thresholds.get(game_name, None)
            first_mean = np.nan
            sessions_sorted = sorted(game.sessions.values(), key=fig_module._session_sort_key)
            for session in sessions_sorted:
                session_rts_raw = []
                for t in session.trials:
                    if target_rule_type is not None:
                        trial_rule = t.additional_info.get("info", {}).get("rule_type")
                        if trial_rule != target_rule_type:
                            continue
                    rt_val = fig_module._extract_trial_rt(t)
                    if np.isfinite(rt_val) and rt_val > 0:
                        session_rts_raw.append(rt_val)

                if len(session_rts_raw) == 0:
                    continue

                excessive_outliers = [rt for rt in session_rts_raw if rt > max_excessive_rt]
                excessive_outlier_pct = (len(excessive_outliers) / len(session_rts_raw) * 100) if session_rts_raw else 0
                if excessive_outlier_pct > max_outlier_pct:
                    continue
                session_rts_after_excessive = [rt for rt in session_rts_raw if rt <= max_excessive_rt]
                if len(session_rts_after_excessive) == 0:
                    continue

                if threshold is not None and threshold > 0:
                    threshold_outliers = [rt for rt in session_rts_after_excessive if rt > threshold]
                    threshold_outlier_pct = (len(threshold_outliers) / len(session_rts_after_excessive) * 100)
                else:
                    threshold_outlier_pct = 0
                if threshold_outlier_pct > max_outlier_pct:
                    continue

                session_rts_final = [rt for rt in session_rts_after_excessive if rt <= threshold]
                if len(session_rts_final) == 0:
                    continue

                first_mean = float(np.mean(session_rts_final))
                break

            row[f"{game_name}_RT"] = first_mean
        rows.append(row)

    return pd.DataFrame(rows)


def collect_first_session_trials(
    manager,
    config: Dict[str, float],
    fig_module,
    games: List[str],
) -> Dict[str, Dict[str, List[float]]]:
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)

    with suppress_output():
        thresholds = fig_module.compute_thresholds_for_games(
            manager=manager,
            games=games,
            max_excessive_rt=max_excessive_rt,
            mad_multiplier=trial_mad_multiplier,
        )

    trials_by_game: Dict[str, Dict[str, List[float]]] = {g: {} for g in games}
    for pid, player in manager.players.items():
        for game_name in games:
            game = player.get_game(game_name)
            if not game or not game.sessions:
                continue

            target_rule_type = None
            if game_name == "NETHER_KNIGHT" and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                sessions_sorted = sorted(game.sessions.values(), key=fig_module._session_sort_key)
                for session in sessions_sorted:
                    target_rule_type = fig_module._get_nether_knight_rule_type(session)
                    if target_rule_type is not None:
                        break

            threshold = thresholds.get(game_name, None)
            sessions_sorted = sorted(game.sessions.values(), key=fig_module._session_sort_key)
            for session in sessions_sorted:
                session_rts_raw = []
                for t in session.trials:
                    if target_rule_type is not None:
                        trial_rule = t.additional_info.get("info", {}).get("rule_type")
                        if trial_rule != target_rule_type:
                            continue
                    rt_val = fig_module._extract_trial_rt(t)
                    if np.isfinite(rt_val) and rt_val > 0:
                        session_rts_raw.append(rt_val)

                if len(session_rts_raw) == 0:
                    continue

                excessive_outliers = [rt for rt in session_rts_raw if rt > max_excessive_rt]
                excessive_outlier_pct = (len(excessive_outliers) / len(session_rts_raw) * 100) if session_rts_raw else 0
                if excessive_outlier_pct > max_outlier_pct:
                    continue
                session_rts_after_excessive = [rt for rt in session_rts_raw if rt <= max_excessive_rt]
                if len(session_rts_after_excessive) == 0:
                    continue

                if threshold is not None and threshold > 0:
                    threshold_outliers = [rt for rt in session_rts_after_excessive if rt > threshold]
                    threshold_outlier_pct = (len(threshold_outliers) / len(session_rts_after_excessive) * 100)
                else:
                    threshold_outlier_pct = 0
                if threshold_outlier_pct > max_outlier_pct:
                    continue

                session_rts_final = [rt for rt in session_rts_after_excessive if rt <= threshold]
                if len(session_rts_final) == 0:
                    continue

                trials_by_game[game_name][str(pid)] = session_rts_final
                break

    return trials_by_game


def _p_from_r(r: float, n: int) -> float:
    if n is None or n < 3 or r is None or np.isnan(r):
        return np.nan
    t_stat = r * np.sqrt((n - 2) / (1 - r**2))
    return float(2 * (1 - stats.t.cdf(abs(t_stat), df=n - 2)))


def compute_trial_matched_correlations(
    trials_by_game: Dict[str, Dict[str, List[float]]],
    pairs: List[Tuple[str, str, str]],
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    rng = np.random.default_rng(seed)
    results: Dict[str, Dict[str, float]] = {}
    for nih_task, mc_task, label in pairs:
        nih_trials = trials_by_game.get(nih_task, {})
        mc_trials = trials_by_game.get(mc_task, {})
        common_pids = sorted(set(nih_trials.keys()) & set(mc_trials.keys()))
        if not common_pids:
            results[label] = {"n": 0, "min_trials_mean": np.nan, "r_mean": np.nan, "r_ci_low": np.nan, "r_ci_high": np.nan, "p_mean": np.nan}
            continue

        min_counts = []
        for pid in common_pids:
            min_counts.append(min(len(nih_trials[pid]), len(mc_trials[pid])))

        r_vals = []
        for _ in range(n_boot):
            x_vals = []
            y_vals = []
            for pid, n_min in zip(common_pids, min_counts):
                if n_min <= 0:
                    continue
                nih_list = nih_trials[pid]
                mc_list = mc_trials[pid]
                nih_idx = rng.choice(len(nih_list), size=n_min, replace=False)
                mc_idx = rng.choice(len(mc_list), size=n_min, replace=False)
                x_vals.append(float(np.mean(np.asarray(nih_list)[nih_idx])))
                y_vals.append(float(np.mean(np.asarray(mc_list)[mc_idx])))
            if len(x_vals) < 3:
                r_vals.append(np.nan)
                continue
            r_vals.append(stats.pearsonr(x_vals, y_vals).statistic)

        r_vals = np.array([v for v in r_vals if np.isfinite(v)], dtype=float)
        if len(r_vals) == 0:
            results[label] = {"n": len(common_pids), "min_trials_mean": float(np.mean(min_counts)), "r_mean": np.nan, "r_ci_low": np.nan, "r_ci_high": np.nan, "p_mean": np.nan}
            continue

        r_mean = float(np.mean(r_vals))
        r_ci_low = float(np.percentile(r_vals, 2.5))
        r_ci_high = float(np.percentile(r_vals, 97.5))
        results[label] = {
            "n": len(common_pids),
            "min_trials_mean": float(np.mean(min_counts)),
            "r_mean": r_mean,
            "r_ci_low": r_ci_low,
            "r_ci_high": r_ci_high,
            "p_mean": _p_from_r(r_mean, len(common_pids)),
        }

    return results


def collect_test_retest_pairs(
    manager,
    config: Dict[str, float],
    fig_module,
    trial_cap: Optional[int] = None,
    first_pair_only: Optional[bool] = None,
) -> Dict[str, pd.DataFrame]:
    games = ["NETHER_KNIGHT", "DOOR_DECIPHER", "BARNYARD_BLAST"]
    if first_pair_only is None:
        first_pair_only = bool(getattr(fig_module, "USE_FIRST_SESSION_PAIR_ONLY", False))
    with suppress_output():
        game_thresholds = fig_module.compute_thresholds_for_games(
            manager,
            games,
            max_excessive_rt=config["max_excessive_rt"],
            mad_multiplier=config["trial_mad_multiplier"],
        )

    def filter_session_trials(session, threshold, rule_type=None) -> Optional[List[float]]:
        session_rts = []
        for t in session.trials:
            if rule_type is not None and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                trial_rule = t.additional_info.get("info", {}).get("rule_type")
                if trial_rule != rule_type:
                    continue
            rt_val = fig_module._extract_trial_rt(t)
            if np.isfinite(rt_val) and rt_val > 0 and rt_val <= config["max_excessive_rt"]:
                session_rts.append(rt_val)
        if len(session_rts) < config["min_samples"]:
            return None
        outliers = [rt for rt in session_rts if rt > threshold]
        outlier_pct = (len(outliers) / len(session_rts)) * 100 if session_rts else 0
        if outlier_pct > config["max_outlier_pct"]:
            return None
        session_rts_final = [rt for rt in session_rts if rt <= threshold]
        if len(session_rts_final) < config["min_samples"]:
            return None
        if trial_cap and len(session_rts_final) > trial_cap:
            session_rts_final = session_rts_final[:trial_cap]
        return session_rts_final

    data_by_game = {g: [] for g in games}
    selected_pids = {g: set() for g in games}
    for pid, player in manager.players.items():
        for game in games:
            if pid in selected_pids[game]:
                continue
            game_data = player.get_game(game)
            if game_data is None:
                continue

            completed_only = [
                s for s in game_data.sessions.values()
                if s.metadata.get("finished", False)
                and fig_module.count_valid_trials(s, config) >= config["min_samples"]
            ]
            completed_only.sort(key=fig_module._session_sort_key)
            session_pairs = fig_module._select_session_pairs(
                completed_only, game, first_pair_only=first_pair_only
            )

            if not session_pairs:
                all_sess = [
                    s for s in game_data.sessions.values()
                    if fig_module.count_valid_trials(s, config) >= config["min_samples"]
                ]
                all_sess.sort(key=fig_module._session_sort_key)
                session_pairs = fig_module._select_session_pairs(
                    all_sess, game, first_pair_only=first_pair_only
                )
                if not session_pairs:
                    continue

            threshold = game_thresholds.get(game)
            if threshold is None:
                continue

            for session_1, session_2, selected_rule_type in session_pairs:
                s1 = filter_session_trials(session_1, threshold, rule_type=selected_rule_type)
                s2 = filter_session_trials(session_2, threshold, rule_type=selected_rule_type)
                if s1 is None or s2 is None:
                    continue

                rt1 = float(np.mean(s1))
                rt2 = float(np.mean(s2))
                delta_hours = fig_module._session_delta_hours(session_1, session_2)
                data_by_game[game].append(
                    {
                        "PID": pid,
                        "Session1": rt1,
                        "Session2": rt2,
                        "DeltaHours": delta_hours,
                        "RuleType": selected_rule_type,
                    }
                )
                selected_pids[game].add(pid)
                break

    return {g: pd.DataFrame(rows) for g, rows in data_by_game.items()}


def build_bm_lswm_df(manager, fig10_module) -> pd.DataFrame:
    session_map = fig10_module.build_session_mapping(manager)
    rows = []
    for pid, player_data in manager.players.items():
        for bm_mode in BUILD_MODES:
            bm_fit = fig10_module.get_first_bm_fit(player_data, bm_mode, session_map)
            if not bm_fit:
                continue
            bm_val = bm_fit["psi_theta"]
            for lswm_form in [1, 2]:
                if hasattr(fig10_module, "get_first_lswm_fit"):
                    lobj = fig10_module.get_first_lswm_fit(player_data, lswm_form, session_map)
                    if not lobj:
                        continue
                    rows.append(
                        {
                            "PID": pid,
                            "BM_Mode": bm_mode,
                            "BM_psi": bm_val,
                            "LSWM_Form": lswm_form,
                            "LSWM_psi": lobj["psi_theta"],
                        }
                    )
                else:
                    all_lswm = fig10_module.get_lswm_fits_by_session(player_data, lswm_form)
                    if not all_lswm:
                        continue
                    for lobj in all_lswm:
                        rows.append(
                            {
                                "PID": pid,
                                "BM_Mode": bm_mode,
                                "BM_psi": bm_val,
                                "LSWM_Form": lswm_form,
                                "LSWM_psi": lobj["psi_theta"],
                            }
                        )
    return pd.DataFrame(rows)


def compute_task_completion_stats(
    df_wide_rt: pd.DataFrame,
    manager,
    demo_df: pd.DataFrame,
    parity_pids: Optional[set] = None,
    bm_lswm_pids: Optional[set] = None,
) -> Dict[str, float]:
    pair_cols = [
        ("Pattern Comparison Processing Speed_RT", "NETHER_KNIGHT_RT", "Nether Knight"),
        ("Dimensional Change Card Sort_RT", "DOOR_DECIPHER_RT", "Door Decipher"),
        ("Flanker Inhibitory Control and Attention_RT", "BARNYARD_BLAST_RT", "Barnyard Blast"),
    ]

    df = df_wide_rt.copy()
    if parity_pids is not None:
        pid_df = pd.DataFrame({"PID": sorted(parity_pids)})
        df = pid_df.merge(df, on="PID", how="left")
    pair_complete_cols = []
    rt_complete_cols = []
    for x_col, y_col, label in pair_cols:
        col_name = f"pair_complete_{label}"
        df[col_name] = df[x_col].notna() & df[y_col].notna()
        pair_complete_cols.append(col_name)
        rt_complete_cols.append(col_name)

    if bm_lswm_pids:
        df["pair_complete_RR_LSWM"] = df["PID"].isin(bm_lswm_pids)
        pair_complete_cols.append("pair_complete_RR_LSWM")

    df["pairs_completed"] = df[pair_complete_cols].sum(axis=1)
    df["rt_pairs_completed"] = df[rt_complete_cols].sum(axis=1)
    if bm_lswm_pids:
        df["bm_lswm_completed"] = df["pair_complete_RR_LSWM"]
    else:
        df["bm_lswm_completed"] = False
    df["pairs_missing"] = len(pair_cols) - df["pairs_completed"]
    if bm_lswm_pids:
        df["pairs_missing"] = len(pair_cols) + 1 - df["pairs_completed"]

    cohort_df = df[df["pairs_completed"] >= 1].copy()
    complete_df = cohort_df[cohort_df["pairs_completed"] == len(pair_cols)]
    partial_df = cohort_df[cohort_df["pairs_completed"] < len(pair_cols)]
    if bm_lswm_pids:
        complete_df = cohort_df[cohort_df["pairs_completed"] == len(pair_cols) + 1]
        partial_df = cohort_df[cohort_df["pairs_completed"] < len(pair_cols) + 1]

    # Evaluation time and session counts from raw sessions
    relevant_games = set(NIH_RT_TASKS + MC_RT_TASKS + [BM_TASK, LSWM_TASK])
    session_stats = {}
    for pid, player in manager.players.items():
        session_entries = []
        for game_name, game in player.games.items():
            if game_name not in relevant_games:
                continue
            for sid, sess in game.sessions.items():
                ts = getattr(sess, "timestamp", None)
                if ts is None:
                    continue
                try:
                    dt = pd.to_datetime(ts)
                except Exception:
                    continue
                if pd.isna(dt):
                    continue
                session_entries.append((dt, sid))
        if not session_entries:
            continue
        session_entries.sort(key=lambda x: x[0])
        start = session_entries[0][0]
        window_end = start + pd.Timedelta(hours=EVAL_WINDOW_HOURS)
        window_entries = [entry for entry in session_entries if entry[0] <= window_end]
        if not window_entries:
            continue
        window_times = [entry[0] for entry in window_entries]
        session_ids = {entry[1] for entry in window_entries}
        eval_days = (max(window_times) - min(window_times)).total_seconds() / 86400.0
        session_stats[pid] = {
            "eval_days": eval_days,
            "session_count": len(session_ids),
        }

    def attach_stats(sub_df: pd.DataFrame) -> pd.DataFrame:
        rows = []
        for pid in sub_df["PID"]:
            if pid not in session_stats:
                continue
            rows.append(
                {
                    "PID": pid,
                    "eval_days": session_stats[pid]["eval_days"],
                    "session_count": session_stats[pid]["session_count"],
                }
            )
        return pd.DataFrame(rows)

    complete_stats = attach_stats(complete_df)
    partial_stats = attach_stats(partial_df)

    eval_p = np.nan
    sessions_p = np.nan
    if not complete_stats.empty and not partial_stats.empty:
        eval_p = stats.mannwhitneyu(
            complete_stats["eval_days"],
            partial_stats["eval_days"],
            alternative="two-sided",
        ).pvalue
        sessions_p = stats.mannwhitneyu(
            complete_stats["session_count"],
            partial_stats["session_count"],
            alternative="two-sided",
        ).pvalue

    rt_only_n = int(
        ((cohort_df["rt_pairs_completed"] >= 1) & (~cohort_df["bm_lswm_completed"])).sum()
    )
    wm_only_n = int(
        ((cohort_df["rt_pairs_completed"] == 0) & (cohort_df["bm_lswm_completed"])).sum()
    )

    # Dropout rates per pair
    dropout_rates = {}
    for x_col, y_col, label in pair_cols:
        n_with_pair = int((cohort_df[x_col].notna() & cohort_df[y_col].notna()).sum())
        n_total = len(cohort_df)
        dropout = (n_total - n_with_pair) / n_total * 100 if n_total else np.nan
        dropout_rates[label] = dropout
    if bm_lswm_pids:
        n_total = len(cohort_df)
        n_with_pair = int(cohort_df["PID"].isin(bm_lswm_pids).sum())
        dropout_rates["RR-LSWM"] = (n_total - n_with_pair) / n_total * 100 if n_total else np.nan

    # Experience vs missingness correlations
    exp_df = add_experience_columns(cohort_df[["PID", "pairs_missing"]], demo_df)
    exp_corr_knowledge = pearson_corr(exp_df, "pairs_missing", "mc_knowledge")
    exp_corr_hours = pearson_corr(exp_df, "pairs_missing", "mc_hours")

    return {
        "cohort_n": int(len(cohort_df)),
        "cohort_label": "parity",
        "complete_n": int(len(complete_df)),
        "partial_n": int(len(partial_df)),
        "pairs_total": int(len(pair_cols) + (1 if bm_lswm_pids else 0)),
        "rt_only_n": rt_only_n,
        "wm_only_n": wm_only_n,
        "eval_days_median_complete": float(complete_stats["eval_days"].median()) if not complete_stats.empty else np.nan,
        "eval_days_median_partial": float(partial_stats["eval_days"].median()) if not partial_stats.empty else np.nan,
        "eval_days_p": float(eval_p),
        "sessions_median_complete": float(complete_stats["session_count"].median()) if not complete_stats.empty else np.nan,
        "sessions_median_partial": float(partial_stats["session_count"].median()) if not partial_stats.empty else np.nan,
        "sessions_p": float(sessions_p),
        "dropout_rates": dropout_rates,
        "missingness_corr_knowledge": exp_corr_knowledge,
        "missingness_corr_hours": exp_corr_hours,
        "eval_window_hours": float(EVAL_WINDOW_HOURS),
    }


def compute_optional_engagement(
    df_wide_rt: pd.DataFrame,
    bm_lswm_pids: set,
    parity_pids: set,
    test_retest_rt: Dict[str, pd.DataFrame],
    reliability_pids: set,
) -> Dict[str, Dict[str, int]]:
    pair_cols = [
        ("Pattern Comparison Processing Speed_RT", "NETHER_KNIGHT_RT"),
        ("Dimensional Change Card Sort_RT", "DOOR_DECIPHER_RT"),
        ("Flanker Inhibitory Control and Attention_RT", "BARNYARD_BLAST_RT"),
    ]
    nih_cols = [
        "Pattern Comparison Processing Speed_RT",
        "Dimensional Change Card Sort_RT",
        "Flanker Inhibitory Control and Attention_RT",
    ]
    pd_cols = ["NETHER_KNIGHT_RT", "DOOR_DECIPHER_RT", "BARNYARD_BLAST_RT"]

    df = df_wide_rt.copy()
    pid_df = pd.DataFrame({"PID": sorted(parity_pids)})
    df = pid_df.merge(df, on="PID", how="left")

    pairs_completed = np.zeros(len(df), dtype=int)
    for x_col, y_col in pair_cols:
        pairs_completed += (df[x_col].notna() & df[y_col].notna()).astype(int)
    bm_mask = df["PID"].isin(bm_lswm_pids)
    pairs_completed += bm_mask.astype(int)
    nih_tasks = df[nih_cols].notna().sum(axis=1) + bm_mask.astype(int)
    pd_tasks = df[pd_cols].notna().sum(axis=1) + bm_mask.astype(int)

    extra_pairs = np.clip(pairs_completed - 1, 0, None)
    extra_nih_tasks = np.clip(nih_tasks - 1, 0, None)
    extra_pd_tasks = np.clip(pd_tasks - 1, 0, None)
    parity_stats = {
        "n": int(len(parity_pids)),
        "pairs_1": int(np.sum(pairs_completed == 1)),
        "pairs_gt1": int(np.sum(pairs_completed > 1)),
        "pairs_all": int(np.sum(pairs_completed == (len(pair_cols) + 1))),
        "nih_tasks_gt1": int(np.sum(nih_tasks > 1)),
        "pd_tasks_gt1": int(np.sum(pd_tasks > 1)),
        "extra_pairs_mean": float(np.mean(extra_pairs)) if len(extra_pairs) else np.nan,
        "extra_pairs_median": float(np.median(extra_pairs)) if len(extra_pairs) else np.nan,
        "extra_nih_tasks_mean": float(np.mean(extra_nih_tasks)) if len(extra_nih_tasks) else np.nan,
        "extra_nih_tasks_median": float(np.median(extra_nih_tasks)) if len(extra_nih_tasks) else np.nan,
        "extra_pd_tasks_mean": float(np.mean(extra_pd_tasks)) if len(extra_pd_tasks) else np.nan,
        "extra_pd_tasks_median": float(np.median(extra_pd_tasks)) if len(extra_pd_tasks) else np.nan,
    }

    game_counts = {pid: 0 for pid in reliability_pids}
    for df_game in test_retest_rt.values():
        for pid in df_game["PID"].unique():
            if pid in game_counts:
                game_counts[pid] += 1
    counts = np.array(list(game_counts.values())) if game_counts else np.array([])
    extra_games = np.clip(counts - 1, 0, None)
    retest_stats = {
        "n": int(len(reliability_pids)),
        "games_1": int(np.sum(counts == 1)),
        "games_gt1": int(np.sum(counts > 1)),
        "games_all": int(np.sum(counts == 3)),
        "extra_games_mean": float(np.mean(extra_games)) if len(extra_games) else np.nan,
        "extra_games_median": float(np.median(extra_games)) if len(extra_games) else np.nan,
    }

    return {"parity": parity_stats, "retest": retest_stats}


def compute_parity_unpaired_pd(
    manager,
    parity_pids: set,
    df_wide_rt: pd.DataFrame,
    bm_lswm_df: pd.DataFrame,
) -> Dict[str, float]:
    # Determine NIH completion for each parity participant.
    df = df_wide_rt[df_wide_rt["PID"].isin(parity_pids)].copy()
    nih_complete = {}
    for _, row in df.iterrows():
        nih_complete[row["PID"]] = {
            "NETHER_KNIGHT": pd.notna(row.get("Pattern Comparison Processing Speed_RT")),
            "DOOR_DECIPHER": pd.notna(row.get("Dimensional Change Card Sort_RT")),
            "BARNYARD_BLAST": pd.notna(row.get("Flanker Inhibitory Control and Attention_RT")),
        }
    lswm_pids = set(bm_lswm_df["PID"].astype(str)) if not bm_lswm_df.empty else set()

    pd_games = {
        "NETHER_KNIGHT": "NETHER_KNIGHT",
        "DOOR_DECIPHER": "DOOR_DECIPHER",
        "BARNYARD_BLAST": "BARNYARD_BLAST",
        "BUILD_MASTER": "BUILD_MASTER",
    }

    totals = {
        "pd_sessions_total": 0,
        "pd_trials_total": 0,
        "pd_sessions_unpaired": 0,
        "pd_trials_unpaired": 0,
        "n_unpaired_participants": 0,
    }
    per_pid_unpaired_sessions = []
    per_pid_unpaired_trials = []

    def _count_game(game) -> tuple[int, int]:
        if game is None or not getattr(game, "sessions", None):
            return 0, 0
        sessions = list(game.sessions.values())
        session_count = len(sessions)
        trial_count = 0
        for sess in sessions:
            trials = getattr(sess, "trials", None)
            if trials is None:
                continue
            trial_count += len(trials)
        return session_count, trial_count

    for pid in parity_pids:
        player = manager.players.get(pid)
        if not player:
            continue
        pd_sessions_total = 0
        pd_trials_total = 0
        pd_sessions_unpaired = 0
        pd_trials_unpaired = 0
        for pd_game in pd_games.values():
            game = player.get_game(pd_game)
            s_count, t_count = _count_game(game)
            pd_sessions_total += s_count
            pd_trials_total += t_count

            if pd_game == "BUILD_MASTER":
                nih_done = pid in lswm_pids
            else:
                nih_done = nih_complete.get(pid, {}).get(pd_game, False)

            if not nih_done and s_count > 0:
                pd_sessions_unpaired += s_count
                pd_trials_unpaired += t_count

        totals["pd_sessions_total"] += pd_sessions_total
        totals["pd_trials_total"] += pd_trials_total
        totals["pd_sessions_unpaired"] += pd_sessions_unpaired
        totals["pd_trials_unpaired"] += pd_trials_unpaired
        if pd_sessions_unpaired > 0:
            totals["n_unpaired_participants"] += 1
            per_pid_unpaired_sessions.append(pd_sessions_unpaired)
            per_pid_unpaired_trials.append(pd_trials_unpaired)

    def _mean(vals: List[int]) -> float:
        return float(np.mean(vals)) if vals else np.nan

    def _median(vals: List[int]) -> float:
        return float(np.median(vals)) if vals else np.nan

    return {
        "n_parity": int(len(parity_pids)),
        "n_unpaired_participants": totals["n_unpaired_participants"],
        "pd_sessions_total": totals["pd_sessions_total"],
        "pd_trials_total": totals["pd_trials_total"],
        "pd_sessions_unpaired": totals["pd_sessions_unpaired"],
        "pd_trials_unpaired": totals["pd_trials_unpaired"],
        "pd_sessions_unpaired_mean": _mean(per_pid_unpaired_sessions),
        "pd_sessions_unpaired_median": _median(per_pid_unpaired_sessions),
        "pd_trials_unpaired_mean": _mean(per_pid_unpaired_trials),
        "pd_trials_unpaired_median": _median(per_pid_unpaired_trials),
    }


def compute_parity_optional_sessions(
    manager,
    parity_pids: set,
    pd_games: List[str],
    nih_games: List[str],
) -> Dict[str, float]:
    totals = {
        "pd_sessions_total": 0,
        "pd_sessions_optional": 0,
        "nih_sessions_total": 0,
        "nih_sessions_optional": 0,
        "pd_optional_participants": 0,
        "nih_optional_participants": 0,
    }

    def _count_sessions(game) -> int:
        if game is None or not getattr(game, "sessions", None):
            return 0
        return len(game.sessions.values())

    for pid in parity_pids:
        player = manager.players.get(pid)
        if not player:
            continue
        pd_optional = 0
        nih_optional = 0
        for game_name in pd_games:
            game = player.get_game(game_name)
            sess_count = _count_sessions(game)
            totals["pd_sessions_total"] += sess_count
            if sess_count > 1:
                pd_optional += sess_count - 1
        for game_name in nih_games:
            game = player.get_game(game_name)
            sess_count = _count_sessions(game)
            totals["nih_sessions_total"] += sess_count
            if sess_count > 1:
                nih_optional += sess_count - 1
        if pd_optional > 0:
            totals["pd_optional_participants"] += 1
        if nih_optional > 0:
            totals["nih_optional_participants"] += 1
        totals["pd_sessions_optional"] += pd_optional
        totals["nih_sessions_optional"] += nih_optional

    return totals


def compute_retest_optional_repeats(
    manager,
    retest_pids: set,
    pd_games: List[str],
) -> Dict[str, float]:
    totals = {
        "pd_sessions_total": 0,
        "pd_sessions_repeat_optional": 0,
        "repeat_optional_participants": 0,
    }

    def _count_sessions(game) -> int:
        if game is None or not getattr(game, "sessions", None):
            return 0
        return len(game.sessions.values())

    for pid in retest_pids:
        player = manager.players.get(pid)
        if not player:
            continue
        optional_repeat = 0
        total_sessions = 0
        for game_name in pd_games:
            game = player.get_game(game_name)
            sess_count = _count_sessions(game)
            total_sessions += sess_count
            if sess_count > 2:
                optional_repeat += sess_count - 2
        totals["pd_sessions_total"] += total_sessions
        totals["pd_sessions_repeat_optional"] += optional_repeat
        if optional_repeat > 0:
            totals["repeat_optional_participants"] += 1

    return totals


def compute_interval_effects(
    test_retest_rt: Dict[str, pd.DataFrame],
    max_interval_days: float = 30.0,
) -> Dict[str, float]:
    rows = []
    for game, df in test_retest_rt.items():
        if df.empty:
            continue
        sub = df.copy()
        sub = sub[sub["DeltaHours"].notna()].copy()
        sub["DeltaDays"] = sub["DeltaHours"] / 24.0
        sub["RTChange"] = (sub["Session2"] - sub["Session1"]).abs()
        sub["Game"] = game
        rows.append(sub)

    if not rows:
        return {}

    all_df = pd.concat(rows, ignore_index=True)
    all_df = all_df[all_df["DeltaDays"] <= max_interval_days].copy()
    if all_df.empty:
        return {}
    median_by_game = all_df.groupby("Game")["DeltaDays"].median()

    overall_corr = pearson_corr(all_df, "DeltaDays", "RTChange")
    under_1 = all_df[all_df["DeltaDays"] < 1.0]
    under_half = all_df[all_df["DeltaDays"] < 0.5]

    overall_pids = int(all_df["PID"].nunique())
    under_1_pids = int(under_1["PID"].nunique())
    under_half_pids = int(under_half["PID"].nunique())

    under_1_corr = pearson_corr(under_1, "DeltaDays", "RTChange")
    under_half_corr = pearson_corr(under_half, "DeltaDays", "RTChange")

    return {
        "interval_min_days": float(all_df["DeltaDays"].min()),
        "interval_max_days": float(all_df["DeltaDays"].max()),
        "interval_median_min_days": float(median_by_game.min()),
        "interval_median_max_days": float(median_by_game.max()),
        "overall_corr": overall_corr,
        "under_1_corr": under_1_corr,
        "under_half_corr": under_half_corr,
        "overall_n": int(len(all_df)),
        "overall_pid_n": overall_pids,
        "under_1_n": int(len(under_1)),
        "under_1_pid_n": under_1_pids,
        "under_half_n": int(len(under_half)),
        "under_half_pid_n": under_half_pids,
    }


def compute_pd_dropout_rates(manager, pd_pids: set, games: List[str]) -> Dict[str, float]:
    if not pd_pids:
        return {}
    dropout_rates = {}
    for game in games:
        complete = 0
        for pid in pd_pids:
            player = manager.players.get(pid)
            if player and game in player.games:
                complete += 1
        dropout = (len(pd_pids) - complete) / len(pd_pids) * 100.0
        dropout_rates[game] = float(dropout)
    return dropout_rates


def compute_pd_task_order(manager, pids: set, games: List[str], focus_game: str) -> Dict[str, Dict[str, float]]:
    if not pids:
        return {}
    earliest = {}
    for pid in pids:
        player = manager.players.get(pid)
        if not player:
            continue
        times = {}
        for game in games:
            game_data = player.get_game(game)
            if game_data is None:
                continue
            for sess in game_data.sessions.values():
                ts = getattr(sess, "timestamp", None)
                if ts is None:
                    continue
                try:
                    dt = pd.to_datetime(ts)
                except Exception:
                    continue
                if pd.isna(dt):
                    continue
                if game not in times or dt < times[game]:
                    times[game] = dt
        if times:
            earliest[pid] = times

    def _pair_after(game_a: str, game_b: str) -> Dict[str, float]:
        n_total = 0
        n_after = 0
        for times in earliest.values():
            if game_a in times and game_b in times:
                n_total += 1
                if times[game_a] > times[game_b]:
                    n_after += 1
        pct = (n_after / n_total * 100.0) if n_total else float("nan")
        return {"n": n_total, "pct": pct}

    pair_stats = {}
    for game in games:
        if game == focus_game:
            continue
        pair_stats[f"{focus_game}_after_{game}"] = _pair_after(focus_game, game)

    n_all = 0
    last_counts = {g: 0 for g in games}
    for times in earliest.values():
        if all(g in times for g in games):
            n_all += 1
            last_game = max(games, key=lambda g: times[g])
            last_counts[last_game] += 1
    last_pcts = {
        g: (last_counts[g] / n_all * 100.0) if n_all else float("nan")
        for g in games
    }

    return {
        "pair_stats": pair_stats,
        "last_counts": last_counts,
        "last_pcts": last_pcts,
        "n_all": n_all,
    }


def compute_pd_order_stats(manager, pids: set, games: List[str]) -> Dict[str, Dict[str, float]]:
    if not pids:
        return {}
    stats = {
        game: {
            "n_task": 0,
            "n_task_with_other": 0,
            "last_count": 0,
            "ranks": [],
        }
        for game in games
    }
    for pid in pids:
        player = manager.players.get(pid)
        if not player:
            continue
        times = {}
        for game in games:
            game_data = player.get_game(game)
            if game_data is None:
                continue
            for sess in game_data.sessions.values():
                ts = getattr(sess, "timestamp", None)
                if ts is None:
                    continue
                try:
                    dt = pd.to_datetime(ts)
                except Exception:
                    continue
                if pd.isna(dt):
                    continue
                if game not in times or dt < times[game]:
                    times[game] = dt
        if not times:
            continue
        ordered = sorted(times.items(), key=lambda item: item[1])
        k = len(ordered)
        for idx, (game, _dt) in enumerate(ordered):
            stats[game]["n_task"] += 1
            stats[game]["ranks"].append(idx + 1)
            if k > 1:
                stats[game]["n_task_with_other"] += 1
                if idx == k - 1:
                    stats[game]["last_count"] += 1

    out = {}
    for game, vals in stats.items():
        ranks = vals["ranks"]
        n_task = vals["n_task"]
        n_task_with_other = vals["n_task_with_other"]
        last_count = vals["last_count"]
        last_pct = (last_count / n_task_with_other * 100.0) if n_task_with_other else np.nan
        median_rank = float(np.median(ranks)) if ranks else np.nan
        mean_rank = float(np.mean(ranks)) if ranks else np.nan
        out[game] = {
            "n_task": n_task,
            "n_task_with_other": n_task_with_other,
            "last_count": last_count,
            "last_pct": last_pct,
            "median_rank": median_rank,
            "mean_rank": mean_rank,
        }
    return out


def compute_engagement_subgroups(
    manager,
    pids: set,
    pd_games: List[str],
    nih_games: List[str],
) -> Dict[str, Dict[str, float]]:
    def _detect_outliers(pid_list: List[str], values_by_pid: Dict[str, int]) -> Dict[str, object]:
        vals = [values_by_pid[pid] for pid in pid_list]
        if len(vals) < 4:
            return {
                "q1": np.nan,
                "q3": np.nan,
                "iqr": np.nan,
                "lower": np.nan,
                "upper": np.nan,
                "outliers": [],
            }
        arr = np.array(vals, dtype=float)
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        if iqr == 0:
            return {
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower": q1,
                "upper": q3,
                "outliers": [],
            }
        lower = q1 - 3 * iqr
        upper = q3 + 3 * iqr
        outliers = []
        for pid in pid_list:
            val = values_by_pid[pid]
            if val < lower or val > upper:
                outliers.append({"PID": pid, "value": val})
        return {
            "q1": q1,
            "q3": q3,
            "iqr": iqr,
            "lower": lower,
            "upper": upper,
            "outliers": outliers,
        }

    def _filter_outliers(vals: List[int]) -> List[int]:
        if len(vals) < 4:
            return vals
        arr = np.array(vals, dtype=float)
        q1, q3 = np.percentile(arr, [25, 75])
        iqr = q3 - q1
        if iqr == 0:
            return vals
        lower = q1 - 3 * iqr
        upper = q3 + 3 * iqr
        return [v for v in vals if lower <= v <= upper]

    def _count_game(game) -> tuple[int, int]:
        if game is None or not getattr(game, "sessions", None):
            return 0, 0
        sessions = list(game.sessions.values())
        session_count = len(sessions)
        trial_count = 0
        for sess in sessions:
            trials = getattr(sess, "trials", None)
            if trials is None:
                continue
            trial_count += len(trials)
        return session_count, trial_count

    pid_counts = {}
    for pid in sorted(pids):
        player = manager.players.get(pid)
        if not player:
            pid_counts[pid] = {"pd_sessions": 0, "pd_trials": 0, "nih_sessions": 0, "nih_trials": 0}
            continue

        p_sess = 0
        p_trials = 0
        for game_name in pd_games:
            game = player.get_game(game_name)
            s_count, t_count = _count_game(game)
            p_sess += s_count
            p_trials += t_count

        n_sess = 0
        n_trials = 0
        for game_name in nih_games:
            game = player.get_game(game_name)
            s_count, t_count = _count_game(game)
            n_sess += s_count
            n_trials += t_count

        pid_counts[pid] = {
            "pd_sessions": p_sess,
            "pd_trials": p_trials,
            "nih_sessions": n_sess,
            "nih_trials": n_trials,
        }

    def _summarize(vals: List[int]) -> Dict[str, float]:
        arr = np.array(vals, dtype=float)
        q1 = float(np.percentile(arr, 25)) if len(arr) else np.nan
        q3 = float(np.percentile(arr, 75)) if len(arr) else np.nan
        return {
            "mean": float(np.mean(arr)) if len(arr) else np.nan,
            "median": float(np.median(arr)) if len(arr) else np.nan,
            "sd": float(np.std(arr, ddof=1)) if len(arr) > 1 else np.nan,
            "sum": float(np.sum(arr)) if len(arr) else np.nan,
            "q1": q1,
            "q3": q3,
            "iqr": float(q3 - q1) if np.isfinite(q1) and np.isfinite(q3) else np.nan,
        }

    both_pids = [
        pid for pid, vals in pid_counts.items()
        if vals["pd_sessions"] > 0 and vals["nih_sessions"] > 0
    ]
    pd_only_pids = [
        pid for pid, vals in pid_counts.items()
        if vals["pd_sessions"] > 0 and vals["nih_sessions"] == 0
    ]

    outliers = {
        "both": {
            "pd_sessions": _detect_outliers(both_pids, {pid: pid_counts[pid]["pd_sessions"] for pid in both_pids}),
            "pd_trials": _detect_outliers(both_pids, {pid: pid_counts[pid]["pd_trials"] for pid in both_pids}),
            "nih_sessions": _detect_outliers(both_pids, {pid: pid_counts[pid]["nih_sessions"] for pid in both_pids}),
            "nih_trials": _detect_outliers(both_pids, {pid: pid_counts[pid]["nih_trials"] for pid in both_pids}),
        },
        "pd_only": {
            "pd_sessions": _detect_outliers(pd_only_pids, {pid: pid_counts[pid]["pd_sessions"] for pid in pd_only_pids}),
            "pd_trials": _detect_outliers(pd_only_pids, {pid: pid_counts[pid]["pd_trials"] for pid in pd_only_pids}),
        },
    }

    def _build_group(pid_list: List[str]) -> Dict[str, float]:
        pd_sessions_raw = [pid_counts[pid]["pd_sessions"] for pid in pid_list]
        pd_trials_raw = [pid_counts[pid]["pd_trials"] for pid in pid_list]
        nih_sessions_raw = [pid_counts[pid]["nih_sessions"] for pid in pid_list]
        nih_trials_raw = [pid_counts[pid]["nih_trials"] for pid in pid_list]
        pd_sessions = _filter_outliers(pd_sessions_raw)
        pd_trials = _filter_outliers(pd_trials_raw)
        nih_sessions = _filter_outliers(nih_sessions_raw)
        nih_trials = _filter_outliers(nih_trials_raw)
        pd_more_sessions = int(np.sum(np.array(pd_sessions_raw) > np.array(nih_sessions_raw))) if pid_list else 0
        pd_more_trials = int(np.sum(np.array(pd_trials_raw) > np.array(nih_trials_raw))) if pid_list else 0
        return {
            "n": len(pid_list),
            "pd_sessions": _summarize(pd_sessions),
            "nih_sessions": _summarize(nih_sessions),
            "pd_trials": _summarize(pd_trials),
            "nih_trials": _summarize(nih_trials),
            "pd_more_sessions_n": pd_more_sessions,
            "pd_more_trials_n": pd_more_trials,
        }

    def _build_pd_only(pid_list: List[str]) -> Dict[str, float]:
        pd_sessions = [pid_counts[pid]["pd_sessions"] for pid in pid_list]
        pd_trials = [pid_counts[pid]["pd_trials"] for pid in pid_list]
        return {
            "n": len(pid_list),
            "pd_sessions": _summarize(pd_sessions),
            "pd_trials": _summarize(pd_trials),
        }

    return {
        "both": _build_group(both_pids),
        "pd_only": _build_pd_only(pd_only_pids),
        "outliers": outliers,
    }


def compute_engagement_sequence(
    manager,
    pids: set,
    pd_games: List[str],
    nih_games: List[str],
) -> Dict[str, int]:
    stats = {
        "n_total": 0,
        "pd_only": 0,
        "nih_only": 0,
        "both": 0,
        "pd_first": 0,
        "nih_first": 0,
        "first_tie": 0,
        "pd_last": 0,
        "nih_last": 0,
        "last_tie": 0,
        "pd_after_nih": 0,
        "nih_after_pd": 0,
        "pd_multi_day": 0,
        "nih_multi_day": 0,
        "ordering_valid": True,
        "nih_time_span_min": None,
    }
    all_nih_times = []

    for pid in sorted(pids):
        player = manager.players.get(pid)
        if not player:
            continue
        pd_times = []
        nih_times = []

        for game_name in pd_games:
            game = player.get_game(game_name)
            if game is None:
                continue
            for sess in game.sessions.values():
                ts = getattr(sess, "timestamp", None)
                if ts is None:
                    continue
                try:
                    dt = pd.to_datetime(ts)
                except Exception:
                    continue
                if pd.isna(dt):
                    continue
                pd_times.append(dt)

        for game_name in nih_games:
            game = player.get_game(game_name)
            if game is None:
                continue
            for sess in game.sessions.values():
                ts = getattr(sess, "timestamp", None)
                if ts is None:
                    continue
                try:
                    dt = pd.to_datetime(ts)
                except Exception:
                    continue
                if pd.isna(dt):
                    continue
                nih_times.append(dt)
                all_nih_times.append(dt)

        if not pd_times and not nih_times:
            continue

        stats["n_total"] += 1
        has_pd = len(pd_times) > 0
        has_nih = len(nih_times) > 0
        if has_pd and not has_nih:
            stats["pd_only"] += 1
            continue
        if has_nih and not has_pd:
            stats["nih_only"] += 1
            continue

        stats["both"] += 1
        min_pd = min(pd_times)
        min_nih = min(nih_times)
        max_pd = max(pd_times)
        max_nih = max(nih_times)
        pd_days = {t.date() for t in pd_times}
        nih_days = {t.date() for t in nih_times}

        if min_pd < min_nih:
            stats["pd_first"] += 1
        elif min_nih < min_pd:
            stats["nih_first"] += 1
        else:
            stats["first_tie"] += 1

        if max_pd > max_nih:
            stats["pd_last"] += 1
        elif max_nih > max_pd:
            stats["nih_last"] += 1
        else:
            stats["last_tie"] += 1
        if max_pd > min_nih:
            stats["pd_after_nih"] += 1
        if max_nih > min_pd:
            stats["nih_after_pd"] += 1
        if len(pd_days) > 1:
            stats["pd_multi_day"] += 1
        if len(nih_days) > 1:
            stats["nih_multi_day"] += 1

    if all_nih_times:
        span = max(all_nih_times) - min(all_nih_times)
        span_min = span.total_seconds() / 60.0
        stats["nih_time_span_min"] = span_min
        if span_min <= 1.0:
            stats["ordering_valid"] = False

    return stats




def compute_admin_order(manager, pids: set, games: List[str]) -> Dict[str, Dict[str, float]]:
    if not pids:
        return {}
    earliest = {}
    for pid in pids:
        player = manager.players.get(pid)
        if not player:
            continue
        times = {}
        for game in games:
            game_data = player.get_game(game)
            if game_data is None:
                continue
            for sess in game_data.sessions.values():
                ts = getattr(sess, "timestamp", None)
                if ts is None:
                    continue
                try:
                    dt = pd.to_datetime(ts)
                except Exception:
                    continue
                if pd.isna(dt):
                    continue
                if game not in times or dt < times[game]:
                    times[game] = dt
        if times:
            earliest[pid] = times

    def _pair_after(game_a: str, game_b: str) -> Dict[str, float]:
        n_total = 0
        n_after = 0
        for times in earliest.values():
            if game_a in times and game_b in times:
                n_total += 1
                if times[game_a] > times[game_b]:
                    n_after += 1
        pct = (n_after / n_total * 100.0) if n_total else float("nan")
        return {"n": n_total, "pct": pct}

    # Focus on Door Decipher relative ordering.
    dd_after_nk = _pair_after("DOOR_DECIPHER", "NETHER_KNIGHT")
    dd_after_bb = _pair_after("DOOR_DECIPHER", "BARNYARD_BLAST")

    # "Last" among the three games using earliest session timestamps.
    n_all = 0
    last_counts = {g: 0 for g in games}
    for times in earliest.values():
        if all(g in times for g in games):
            n_all += 1
            last_game = max(games, key=lambda g: times[g])
            last_counts[last_game] += 1
    last_pcts = {
        g: (last_counts[g] / n_all * 100.0) if n_all else float("nan")
        for g in games
    }

    return {
        "dd_after_nk": dd_after_nk,
        "dd_after_bb": dd_after_bb,
        "last_counts": last_counts,
        "last_pcts": last_pcts,
        "n_all_three": n_all,
    }


def compute_session_exclusion_breakdown(
    manager,
    fig_module,
    pids: set,
    games: List[str],
    config: Dict[str, float],
) -> Dict[str, Dict[str, float]]:
    if not pids:
        return {}
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)

    thresholds = fig_module.compute_thresholds_for_games(
        manager,
        games,
        max_excessive_rt=max_excessive_rt,
        mad_multiplier=trial_mad_multiplier,
    )

    reasons = {
        "no_valid_trials": 0,
        "excessive_outlier_pct": 0,
        "all_trials_excessive_step1": 0,
        "threshold_outlier_pct": 0,
        "all_trials_exceeded_threshold": 0,
    }
    subject_reason_counts = {}
    sessions_total = 0
    sessions_excluded = 0

    for pid in pids:
        player = manager.get_player(pid)
        if not player:
            continue
        subject_reason_counts.setdefault(pid, {"incomplete": 0, "elongated": 0})
        for game_name in games:
            game = player.get_game(game_name)
            if not game or not game.sessions:
                continue
            sessions_total += len(game.sessions)

            target_rule_type = None
            if game_name == "NETHER_KNIGHT" and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                sessions_sorted = sorted(game.sessions.values(), key=fig_module._session_sort_key)
                for session in sessions_sorted:
                    target_rule_type = fig_module._get_nether_knight_rule_type(session)
                    if target_rule_type is not None:
                        break

            threshold = thresholds.get(game_name)
            for session in game.sessions.values():
                session_rts_raw = []
                for t in session.trials:
                    if target_rule_type is not None:
                        trial_rule = t.additional_info.get("info", {}).get("rule_type")
                        if trial_rule != target_rule_type:
                            continue
                    rt_val = fig_module._extract_trial_rt(t)
                    if np.isfinite(rt_val) and rt_val > 0:
                        session_rts_raw.append(rt_val)

                if len(session_rts_raw) == 0:
                    reasons["no_valid_trials"] += 1
                    sessions_excluded += 1
                    subject_reason_counts[pid]["incomplete"] += 1
                    continue

                excessive_outliers = [rt for rt in session_rts_raw if rt > max_excessive_rt]
                excessive_outlier_pct = (len(excessive_outliers) / len(session_rts_raw) * 100) if session_rts_raw else 0
                if excessive_outlier_pct > max_outlier_pct:
                    reasons["excessive_outlier_pct"] += 1
                    sessions_excluded += 1
                    subject_reason_counts[pid]["elongated"] += 1
                    continue

                session_rts_after_excessive = [rt for rt in session_rts_raw if rt <= max_excessive_rt]
                if len(session_rts_after_excessive) == 0:
                    reasons["all_trials_excessive_step1"] += 1
                    sessions_excluded += 1
                    subject_reason_counts[pid]["elongated"] += 1
                    continue

                if threshold is not None and threshold > 0:
                    threshold_outliers = [rt for rt in session_rts_after_excessive if rt > threshold]
                    threshold_outlier_pct = (len(threshold_outliers) / len(session_rts_after_excessive) * 100)
                else:
                    threshold_outlier_pct = 0

                if threshold_outlier_pct > max_outlier_pct:
                    reasons["threshold_outlier_pct"] += 1
                    sessions_excluded += 1
                    subject_reason_counts[pid]["elongated"] += 1
                    continue

                session_rts_final = [rt for rt in session_rts_after_excessive if rt <= threshold]
                if len(session_rts_final) == 0:
                    reasons["all_trials_exceeded_threshold"] += 1
                    sessions_excluded += 1
                    subject_reason_counts[pid]["elongated"] += 1

    incomplete = reasons["no_valid_trials"]
    elongated = (
        reasons["excessive_outlier_pct"]
        + reasons["all_trials_excessive_step1"]
        + reasons["threshold_outlier_pct"]
        + reasons["all_trials_exceeded_threshold"]
    )
    excluded = sessions_excluded
    incomplete_pct = (incomplete / excluded * 100.0) if excluded else np.nan
    elongated_pct = (elongated / excluded * 100.0) if excluded else np.nan

    subject_dominant = {"incomplete": 0, "elongated": 0}
    subject_with_exclusions = 0
    for counts in subject_reason_counts.values():
        total = counts["incomplete"] + counts["elongated"]
        if total == 0:
            continue
        subject_with_exclusions += 1
        if counts["elongated"] > counts["incomplete"]:
            subject_dominant["elongated"] += 1
        else:
            subject_dominant["incomplete"] += 1

    subject_incomplete_pct = (
        subject_dominant["incomplete"] / subject_with_exclusions * 100.0
        if subject_with_exclusions
        else np.nan
    )
    subject_elongated_pct = (
        subject_dominant["elongated"] / subject_with_exclusions * 100.0
        if subject_with_exclusions
        else np.nan
    )

    return {
        "sessions_total": sessions_total,
        "sessions_excluded": excluded,
        "reasons": reasons,
        "categories": {"incomplete": incomplete, "elongated": elongated},
        "categories_pct": {"incomplete": incomplete_pct, "elongated": elongated_pct},
        "subject_dominant": subject_dominant,
        "subject_dominant_pct": {
            "incomplete": subject_incomplete_pct,
            "elongated": subject_elongated_pct,
        },
        "subjects_with_exclusions": subject_with_exclusions,
    }


def collect_parity_dropout_details(
    manager,
    fig6_module,
    pids: set,
    games: List[str],
    config: Dict[str, float],
    pid_flags: Dict[str, Dict[str, bool]],
) -> pd.DataFrame:
    if not pids:
        return pd.DataFrame()
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)

    thresholds = fig6_module.compute_thresholds_for_games(
        manager=manager,
        games=games,
        max_excessive_rt=max_excessive_rt,
        mad_multiplier=trial_mad_multiplier,
    )
    rows = []
    for pid in sorted(pids):
        player = manager.get_player(pid)
        for game_name in games:
            raw_rts = []
            sessions_total = 0
            sessions_kept = 0
            if player:
                game = player.get_game(game_name)
                if game and game.sessions:
                    sessions_total = len(game.sessions)
                    target_rule_type = None
                    if game_name == "NETHER_KNIGHT" and fig6_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                        sessions_sorted = sorted(game.sessions.values(), key=fig6_module._session_sort_key)
                        for session in sessions_sorted:
                            target_rule_type = fig6_module._get_nether_knight_rule_type(session)
                            if target_rule_type is not None:
                                break
                    for session in game.sessions.values():
                        for trial in session.trials:
                            if target_rule_type is not None:
                                trial_rule = trial.additional_info.get("info", {}).get("rule_type")
                                if trial_rule != target_rule_type:
                                    continue
                            rt_val = fig6_module._extract_trial_rt(trial)
                            if np.isfinite(rt_val) and rt_val > 0:
                                raw_rts.append(rt_val)
            with suppress_output():
                filtered_rts, _raw_count, kept_count, _sess_total, lost_sess = fig6_module.filter_player_game_sessions(
                    manager,
                    pid,
                    game_name,
                    thresholds.get(game_name),
                    max_outlier_pct,
                    max_excessive_rt,
                )
            sessions_kept = max(sessions_total - lost_sess, 0)
            filtered_rts = filtered_rts or []
            row = {
                "PID": pid,
                "dropout_type": "parity_qc",
                "game": game_name,
                "raw_trials": len(raw_rts),
                "filtered_trials": len(filtered_rts),
                "raw_mean_rt": float(np.nanmean(raw_rts)) if raw_rts else np.nan,
                "filtered_mean_rt": float(np.nanmean(filtered_rts)) if filtered_rts else np.nan,
                "sessions_total": sessions_total,
                "sessions_kept": sessions_kept,
            }
            row.update(pid_flags.get(pid, {}))
            rows.append(row)
    return pd.DataFrame(rows)


def _count_bm_trials(player_data, bm_modes: List[str]) -> Tuple[int, int]:
    bm_game = player_data.get_game(BM_TASK)
    if not bm_game:
        return 0, 0
    sessions_total = len(bm_game.sessions)
    count = 0
    for sess in bm_game.sessions.values():
        for trial in sess.trials:
            if trial.additional_info.get("game_mode") not in bm_modes:
                continue
            if trial.difficulty is None:
                continue
            count += 1
    return sessions_total, count


def _count_lswm_trials(player_data, list_forms: List[int]) -> Tuple[int, int]:
    lswm_game = player_data.get_game(LSWM_TASK)
    if not lswm_game:
        return 0, 0
    sessions_total = len(lswm_game.sessions)
    prefixes = [f"LSWM_{form}List_" for form in list_forms]
    count = 0
    for sess in lswm_game.sessions.values():
        for trial in sess.trials:
            item_id = trial.additional_info.get("ItemID", "")
            if not any(prefix in item_id for prefix in prefixes):
                continue
            if trial.difficulty is None:
                continue
            count += 1
    return sessions_total, count


def collect_bm_lswm_dropout_details(
    manager,
    pids: set,
    pid_flags: Dict[str, Dict[str, bool]],
) -> pd.DataFrame:
    if not pids:
        return pd.DataFrame()
    rows = []
    for pid in sorted(pids):
        player = manager.get_player(pid)
        if not player:
            continue
        bm_sessions, bm_trials = _count_bm_trials(player, BUILD_MODES)
        bm_row = {
            "PID": pid,
            "dropout_type": "parity_qc",
            "game": BM_TASK,
            "raw_trials": bm_trials,
            "filtered_trials": bm_trials,
            "raw_mean_rt": np.nan,
            "filtered_mean_rt": np.nan,
            "sessions_total": bm_sessions,
            "sessions_kept": bm_sessions,
        }
        bm_row.update(pid_flags.get(pid, {}))
        rows.append(bm_row)

        lswm_sessions, lswm_trials = _count_lswm_trials(player, [1, 2])
        lswm_row = {
            "PID": pid,
            "dropout_type": "parity_qc",
            "game": LSWM_TASK,
            "raw_trials": lswm_trials,
            "filtered_trials": lswm_trials,
            "raw_mean_rt": np.nan,
            "filtered_mean_rt": np.nan,
            "sessions_total": lswm_sessions,
            "sessions_kept": lswm_sessions,
        }
        lswm_row.update(pid_flags.get(pid, {}))
        rows.append(lswm_row)
    return pd.DataFrame(rows)


def collect_reliability_dropout_details(
    manager,
    fig8_module,
    pids: set,
    games: List[str],
    config: Dict[str, float],
    pid_flags: Dict[str, Dict[str, bool]],
) -> pd.DataFrame:
    if not pids:
        return pd.DataFrame()
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    min_samples = config.get("min_samples", 5)

    thresholds = fig8_module.compute_thresholds_for_games(
        manager,
        games,
        max_excessive_rt=max_excessive_rt,
        mad_multiplier=trial_mad_multiplier,
    )

    def _filter_session_trials(session, threshold, rule_type=None):
        session_rts = []
        for trial in session.trials:
            if rule_type is not None and fig8_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                trial_rule = trial.additional_info.get("info", {}).get("rule_type")
                if trial_rule != rule_type:
                    continue
            rt_val = fig8_module._extract_trial_rt(trial)
            if np.isfinite(rt_val) and rt_val > 0 and rt_val <= max_excessive_rt:
                session_rts.append(rt_val)
        if len(session_rts) < min_samples:
            return None
        outliers = [rt for rt in session_rts if rt > threshold]
        outlier_pct = (len(outliers) / len(session_rts)) * 100 if session_rts else 0
        if outlier_pct > max_outlier_pct:
            return None
        session_rts_final = [rt for rt in session_rts if rt <= threshold]
        if len(session_rts_final) < min_samples:
            return None
        return session_rts_final

    rows = []
    for pid in sorted(pids):
        player = manager.get_player(pid)
        for game_name in games:
            raw_rts = []
            filtered_rts = []
            sessions_total = 0
            sessions_kept = 0
            if player:
                game = player.get_game(game_name)
                if game and game.sessions:
                    sessions_total = len(game.sessions)
                    target_rule_type = None
                    if game_name == "NETHER_KNIGHT" and fig8_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                        sessions_sorted = sorted(game.sessions.values(), key=fig8_module._session_sort_key)
                        for session in sessions_sorted:
                            target_rule_type = fig8_module._get_nether_knight_rule_type(session)
                            if target_rule_type is not None:
                                break
                    for session in game.sessions.values():
                        for trial in session.trials:
                            if target_rule_type is not None:
                                trial_rule = trial.additional_info.get("info", {}).get("rule_type")
                                if trial_rule != target_rule_type:
                                    continue
                            rt_val = fig8_module._extract_trial_rt(trial)
                            if np.isfinite(rt_val) and rt_val > 0:
                                raw_rts.append(rt_val)
                        threshold = thresholds.get(game_name)
                        if threshold is None:
                            continue
                        kept = _filter_session_trials(session, threshold, rule_type=target_rule_type)
                        if kept is None:
                            continue
                        sessions_kept += 1
                        filtered_rts.extend(kept)
            row = {
                "PID": pid,
                "dropout_type": "reliability_qc",
                "game": game_name,
                "raw_trials": len(raw_rts),
                "filtered_trials": len(filtered_rts),
                "raw_mean_rt": float(np.nanmean(raw_rts)) if raw_rts else np.nan,
                "filtered_mean_rt": float(np.nanmean(filtered_rts)) if filtered_rts else np.nan,
                "sessions_total": sessions_total,
                "sessions_kept": sessions_kept,
            }
            row.update(pid_flags.get(pid, {}))
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    warnings.filterwarnings("ignore")

    # Load figure modules
    fig5 = load_module("Fig5", FIG_DIR / "Fig5.py")
    fig6 = load_module("Fig6", FIG_DIR / "Fig6.py")
    fig7 = load_module("Fig7", FIG_DIR / "Fig7.py")
    # Figure numbering swap: 8<-10 (BM/LSWM), 9<-8 (RT retest), 10<-9 (gRT retest)
    fig8 = load_module("Fig8", FIG_DIR / "Fig9.py")
    fig9 = load_module("Fig9", FIG_DIR / "Fig10.py")
    fig10 = load_module("Fig10", FIG_DIR / "Fig8.py")

    # Load data
    demo_df = load_demographics(DEMOGRAPHICS_PATH)

    from src.data_structures.game_data import GameDataManager

    manager = GameDataManager.load_from_pickle(project_root / "data" / "structures" / "merged_structure.pkl")
    filter_manager_to_demographics(manager, demo_df)

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    # Participant sets from Fig5
    (
        _pd_games,
        consented_ids,
        pd_ids,
        pair_ids,
        test_retest_ids,
        _iceracer_ids,
        _bm_ss_pair_ids,
        other_study_ids,
    ) = fig5.compute_participant_sets(manager)

    eligible_ids = pair_ids | test_retest_ids
    eligible_both_ids = pair_ids & test_retest_ids
    eligible_a_only_ids = pair_ids - test_retest_ids
    eligible_b_only_ids = test_retest_ids - pair_ids
    other_study_only_ids = other_study_ids - eligible_ids
    pd_nonuseful_ids = pd_ids - eligible_ids - other_study_only_ids

    parity_all_pids = fig5._compute_parity_pids(manager, fig6, config, fig10)

    # Parity datasets (RT and gRT) - first valid session per task
    df_wide_rt = build_parity_wide_df_first_session(manager, config, fig6)
    df_wide_grt = build_parity_wide_df_first_session(manager, config, fig7)

    # Reliability datasets (RT and gRT) - first valid session pair per game
    test_retest_rt = collect_test_retest_pairs(manager, config, fig8)
    test_retest_grt = collect_test_retest_pairs(manager, config, fig9)

    reliability_pids = set()
    for df in test_retest_rt.values():
        if not df.empty:
            reliability_pids |= set(df["PID"])

    analysis_ids = parity_all_pids | reliability_pids
    analysis_both_ids = parity_all_pids & reliability_pids
    analysis_a_only_ids = parity_all_pids - reliability_pids
    analysis_b_only_ids = reliability_pids - parity_all_pids

    parity_dropouts = pair_ids - parity_all_pids
    reliability_dropouts = test_retest_ids - reliability_pids
    pid_flags = {}
    for pid in sorted(set(pair_ids) | set(test_retest_ids)):
        pid_flags[pid] = {
            "eligible_parity": pid in pair_ids,
            "eligible_reliability": pid in test_retest_ids,
            "retained_parity": pid in parity_all_pids,
            "retained_reliability": pid in reliability_pids,
            "parity_dropout": pid in parity_dropouts,
            "reliability_dropout": pid in reliability_dropouts,
        }

    # S1 demographics summary (analysis cohort)
    demographics_summary = compute_demographics_summary(demo_df, analysis_ids)

    # Restrict all downstream analyses to the analysis cohort only.
    df_wide_rt = df_wide_rt[df_wide_rt["PID"].isin(analysis_ids)].copy()
    df_wide_grt = df_wide_grt[df_wide_grt["PID"].isin(analysis_ids)].copy()
    test_retest_rt = {g: df[df["PID"].isin(analysis_ids)].copy() for g, df in test_retest_rt.items()}
    test_retest_grt = {g: df[df["PID"].isin(analysis_ids)].copy() for g, df in test_retest_grt.items()}

    # Parity cohort for covariate summaries (RT pairs; analysis cohort only)
    pair_mask = False
    for nih_task, mc_task, _label in PAIR_LABELS:
        pair_mask = pair_mask | (
            df_wide_rt[f"{nih_task}_RT"].notna() & df_wide_rt[f"{mc_task}_RT"].notna()
        )
    parity_cohort = df_wide_rt[pair_mask].copy()
    parity_rt_pids = set(parity_cohort["PID"])

    # BM vs LSWM dataset (analysis cohort only)
    bm_lswm_df = build_bm_lswm_df(manager, fig10)
    bm_lswm_df = bm_lswm_df[bm_lswm_df["PID"].isin(analysis_ids)].copy()
    bm_lswm_pids = set(bm_lswm_df["PID"].astype(str)) if not bm_lswm_df.empty else set()

    # Covariates
    parity_rt_cov = add_epilepsy_med_columns(parity_cohort[["PID"]], demo_df)
    parity_cohort_cov = parity_rt_cov.dropna()
    parity_epilepsy_n = int(parity_cohort_cov["epilepsy_status"].sum())
    parity_no_epilepsy_n = int(len(parity_cohort_cov) - parity_epilepsy_n)
    parity_medicated_n = int(
        parity_cohort_cov[parity_cohort_cov["epilepsy_status"] == 1]["med_status"].sum()
    )

    parity_all_cov = add_epilepsy_med_columns(
        pd.DataFrame({"PID": sorted(parity_all_pids)}), demo_df
    )
    parity_all_epilepsy_n = int(parity_all_cov["epilepsy_status"].sum())
    parity_all_no_epilepsy_n = int(len(parity_all_cov) - parity_all_epilepsy_n)
    parity_all_medicated_n = int(
        parity_all_cov[parity_all_cov["epilepsy_status"] == 1]["med_status"].sum()
    )

    reliability_cov = add_epilepsy_med_columns(pd.DataFrame({"PID": sorted(reliability_pids)}), demo_df)
    reliability_epilepsy_n = int(reliability_cov["epilepsy_status"].sum())
    reliability_no_epilepsy_n = int(len(reliability_cov) - reliability_epilepsy_n)
    reliability_medicated_n = int(
        reliability_cov[reliability_cov["epilepsy_status"] == 1]["med_status"].sum()
    )

    # S2: Covariate-adjusted parity (RT) correlations
    s2_parity_adjusted = {}
    parity_rt_cov_df = add_epilepsy_med_columns(df_wide_rt[["PID"] + [
        f"{nih}_RT" for nih, _mc, _label in PAIR_LABELS
    ] + [
        f"{mc}_RT" for _nih, mc, _label in PAIR_LABELS
    ]], demo_df)

    for nih_task, mc_task, label in PAIR_LABELS:
        x_col = f"{nih_task}_RT"
        y_col = f"{mc_task}_RT"
        res = partial_corr(parity_rt_cov_df, x_col, y_col, ["epilepsy_status", "med_status"])
        s2_parity_adjusted[label] = res

    s2_bm_lswm_adj = {}
    if not bm_lswm_df.empty:
        bm_cov = add_epilepsy_med_columns(bm_lswm_df, demo_df)
        for form in sorted(bm_lswm_df["LSWM_Form"].unique()):
            sub = bm_cov[bm_cov["LSWM_Form"] == form]
            s2_bm_lswm_adj[f"LSWM_Form_{int(form)}"] = partial_corr(
                sub, "BM_psi", "LSWM_psi", ["epilepsy_status", "med_status"]
            )

    # S2: Covariate-adjusted reliability correlations (RT)
    s2_reliability_adjusted = {}
    for game, df in test_retest_rt.items():
        if df.empty:
            s2_reliability_adjusted[game] = {"r": np.nan, "p": np.nan, "n": 0}
            continue
        df_cov = add_epilepsy_med_columns(df, demo_df)
        res = partial_corr(df_cov, "Session1", "Session2", ["epilepsy_status", "med_status"])
        s2_reliability_adjusted[game] = res

    # S3: Experience vs PD performance (RT/gRT)
    s3_experience_rt = []
    s3_experience_grt = []
    for df_wide, tag in [(df_wide_rt, "RT"), (df_wide_grt, "gRT")]:
        df_exp = add_experience_columns(df_wide, demo_df)
        for mc_task in MC_RT_TASKS:
            y_col = f"{mc_task}_RT"
            for exp_col in ["mc_knowledge", "mc_hours"]:
                res = pearson_corr(df_exp, exp_col, y_col)
                row = {
                    "metric": tag,
                    "game": mc_task,
                    "experience": exp_col,
                    **res,
                }
                if tag == "RT":
                    s3_experience_rt.append(row)
                else:
                    s3_experience_grt.append(row)

    # S3: Experience vs working memory threshold (BM psi)
    s3_bm_experience = []
    if not bm_lswm_df.empty:
        bm_exp_df = add_experience_columns(
            bm_lswm_df[["PID", "BM_psi"]].drop_duplicates(), demo_df
        )
        for exp_col in ["mc_knowledge", "mc_hours"]:
            res = pearson_corr(bm_exp_df, exp_col, "BM_psi")
            s3_bm_experience.append({"experience": exp_col, **res})

    # S3: Experience-adjusted test-retest reliability
    s3_retest_rt_adj = {}
    s3_retest_grt_adj = {}
    for game, df in test_retest_rt.items():
        if df.empty:
            s3_retest_rt_adj[game] = {"r": np.nan, "p": np.nan, "n": 0}
            continue
        df_cov = add_experience_columns(df, demo_df)
        res = partial_corr(df_cov, "Session1", "Session2", ["mc_knowledge", "mc_hours"])
        s3_retest_rt_adj[game] = res
    for game, df in test_retest_grt.items():
        if df.empty:
            s3_retest_grt_adj[game] = {"r": np.nan, "p": np.nan, "n": 0}
            continue
        df_cov = add_experience_columns(df, demo_df)
        res = partial_corr(df_cov, "Session1", "Session2", ["mc_knowledge", "mc_hours"])
        s3_retest_grt_adj[game] = res

    # S3: Experience-adjusted parity correlations (RT/gRT)
    s3_parity_rt_adj = {}
    s3_parity_grt_adj = {}
    df_rt_exp = add_experience_columns(df_wide_rt, demo_df)
    df_grt_exp = add_experience_columns(df_wide_grt, demo_df)
    for nih_task, mc_task, label in PAIR_LABELS:
        x_col = f"{nih_task}_RT"
        y_col = f"{mc_task}_RT"
        s3_parity_rt_adj[label] = partial_corr(df_rt_exp, x_col, y_col, ["mc_knowledge", "mc_hours"])
        s3_parity_grt_adj[label] = partial_corr(df_grt_exp, x_col, y_col, ["mc_knowledge", "mc_hours"])

    s3_bm_lswm_adj = {}
    if not bm_lswm_df.empty:
        bm_exp_full = add_experience_columns(bm_lswm_df, demo_df)
        for form in sorted(bm_lswm_df["LSWM_Form"].unique()):
            sub = bm_exp_full[bm_exp_full["LSWM_Form"] == form]
            s3_bm_lswm_adj[f"LSWM_Form_{form}"] = partial_corr(
                sub, "BM_psi", "LSWM_psi", ["mc_knowledge", "mc_hours"]
            )

    # S4: Power analysis and Bayes factors
    s4_parity_raw = {}
    mean_mad_multiplier = config.get("mean_mad_multiplier", 3.0)
    all_games = NIH_RT_TASKS + MC_RT_TASKS
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)
    thresholds = fig6.compute_thresholds_for_games(
        manager=manager,
        games=all_games,
        max_excessive_rt=max_excessive_rt,
        mad_multiplier=trial_mad_multiplier,
    )
    df_rt_fig6 = fig6.build_first_session_rt_wide_table(
        manager=manager,
        games=all_games,
        thresholds=thresholds,
        max_excessive_rt=max_excessive_rt,
        max_outlier_pct=max_outlier_pct,
    )
    combined_df_fig6 = fig6.build_combined_df_from_manager(manager, filter_game_names=None)
    df_acc_fig6 = fig6.build_accuracy_wide_table(combined_df=combined_df_fig6, games=all_games)
    df_wide_rt_power = pd.merge(df_rt_fig6, df_acc_fig6, on="PID", how="inner")
    df_wide_rt_power = fig6.do_final_value_exclusion(df_wide_rt_power, mad_multiplier=mean_mad_multiplier)
    for nih_task, mc_task, label in PAIR_LABELS:
        res = pearson_corr(df_wide_rt_power, f"{nih_task}_RT", f"{mc_task}_RT")
        res["power"] = power_for_corr(res["r"], res["n"])
        res["bf10"] = bayes_factor_pearson(res["r"], res["n"])
        s4_parity_raw[label] = res

    s4_bm_lswm = {}
    if not bm_lswm_df.empty:
        for form in sorted(bm_lswm_df["LSWM_Form"].unique()):
            sub = bm_lswm_df[bm_lswm_df["LSWM_Form"] == form]
            res = pearson_corr(sub, "BM_psi", "LSWM_psi")
            res["bf10"] = bayes_factor_pearson(res["r"], res["n"])
            s4_bm_lswm[f"LSWM_Form_{form}"] = res

    s4_required_n = required_n_for_corr(0.30, power=0.8, alpha=0.05)

    # S5: Task completion and selection effects
    s5_completion_rt = compute_task_completion_stats(
        df_wide_rt,
        manager,
        demo_df,
        parity_pids=parity_rt_pids,
        bm_lswm_pids=None,
    )
    s5_completion_all = compute_task_completion_stats(
        df_wide_rt,
        manager,
        demo_df,
        parity_pids=parity_all_pids,
        bm_lswm_pids=bm_lswm_pids,
    )
    s5_pd_dropout = compute_pd_dropout_rates(
        manager,
        analysis_ids,
        ["NETHER_KNIGHT", "DOOR_DECIPHER", "BARNYARD_BLAST"],
    )
    s5_admin_order_pd = compute_pd_task_order(
        manager,
        analysis_ids,
        ["NETHER_KNIGHT", "DOOR_DECIPHER", "BARNYARD_BLAST", "BUILD_MASTER"],
        focus_game="DOOR_DECIPHER",
    )
    s5_pd_order_stats = compute_pd_order_stats(
        manager,
        analysis_ids,
        ["NETHER_KNIGHT", "DOOR_DECIPHER", "BARNYARD_BLAST", "BUILD_MASTER"],
    )
    s5_parity_exclusions = compute_session_exclusion_breakdown(
        manager,
        fig6,
        parity_rt_pids,
        NIH_RT_TASKS + MC_RT_TASKS,
        config,
    )

    # S6: Test-retest interval effects (analysis cohort only)
    test_retest_rt_analysis = {
        game: df[df["PID"].isin(analysis_ids)].copy()
        for game, df in test_retest_rt.items()
    }
    s6_intervals = compute_interval_effects(test_retest_rt_analysis, max_interval_days=30.0)

    # QC dropout details (per participant × game)
    dropout_parity_df = collect_parity_dropout_details(
        manager,
        fig6,
        parity_dropouts,
        NIH_RT_TASKS + MC_RT_TASKS,
        config,
        pid_flags,
    )
    dropout_parity_bm_df = collect_bm_lswm_dropout_details(
        manager,
        parity_dropouts,
        pid_flags,
    )
    if not dropout_parity_bm_df.empty:
        dropout_parity_df = pd.concat(
            [dropout_parity_df, dropout_parity_bm_df], ignore_index=True
        )
    dropout_reliability_df = collect_reliability_dropout_details(
        manager,
        fig8,
        reliability_dropouts,
        MC_RT_TASKS,
        config,
        pid_flags,
    )
    dropout_detail_df = pd.concat(
        [dropout_parity_df, dropout_reliability_df], ignore_index=True
    )
    dropout_detail_path = OUTPUT_DIR / "QC_Dropouts_Detail.csv"
    dropout_detail_df.to_csv(dropout_detail_path, index=False, na_rep="NA")

    # QC dropout reason classification + insufficient-trial counts
    combined_df = fig6.build_combined_df_from_manager(manager, filter_game_names=None)
    all_games = NIH_RT_TASKS + MC_RT_TASKS
    with suppress_output():
        df_allgames_rt, _summary_df = fig6.filter_rt_all_games_once(
            manager=manager,
            combined_df=combined_df,
            games=all_games,
            mad_multiplier=config.get("trial_mad_multiplier", 4.0),
            max_excessive_rt=config.get("max_excessive_rt", 10.0),
            max_outlier_pct=config.get("max_outlier_pct", 33.0),
        )
    df_allgames_acc = fig6.build_accuracy_wide_table(combined_df=combined_df, games=all_games)
    df_wide_pre = pd.merge(df_allgames_rt, df_allgames_acc, on="PID", how="inner")
    if config.get("remove_final_outlier_participants", True):
        df_wide_post = fig6.do_final_value_exclusion(
            df_wide_pre, mad_multiplier=config.get("mean_mad_multiplier", 3.0)
        )
    else:
        df_wide_post = df_wide_pre

    def _pair_mask(df):
        mask = False
        for nih_task, mc_task, _label in PAIR_LABELS:
            mask = mask | (
                df[f"{nih_task}_RT"].notna() & df[f"{mc_task}_RT"].notna()
            )
        return mask

    parity_pre_final = set(df_wide_pre[_pair_mask(df_wide_pre)]["PID"])
    parity_post_final = set(df_wide_post[_pair_mask(df_wide_post)]["PID"])
    parity_mean_rt_outliers = parity_pre_final - parity_post_final

    parity_reason = {}
    parity_pairs = [
        (PAIR_LABELS[0][0], PAIR_LABELS[0][1]),
        (PAIR_LABELS[1][0], PAIR_LABELS[1][1]),
        (PAIR_LABELS[2][0], PAIR_LABELS[2][1]),
    ]
    parity_qc = dropout_detail_df[dropout_detail_df["dropout_type"] == "parity_qc"]
    for pid in sorted(parity_dropouts):
        if pid in parity_mean_rt_outliers:
            parity_reason[pid] = "mean_rt_too_high"
            continue
        sub = parity_qc[parity_qc["PID"] == pid]
        raw = sub.pivot_table(index="PID", columns="game", values="raw_trials", aggfunc="max").fillna(0)
        raw_pair = False
        if not raw.empty:
            row = raw.iloc[0]
            for nih_task, mc_task in parity_pairs:
                if row.get(nih_task, 0) > 0 and row.get(mc_task, 0) > 0:
                    raw_pair = True
                    break
        parity_reason[pid] = "too_many_outliers" if raw_pair else "insufficient_trials"

    reliability_reason = {}
    min_samples = config.get("min_samples", 5)
    for pid in sorted(reliability_dropouts):
        player = manager.get_player(pid)
        max_raw_sessions = 0
        if player:
            for game in MC_RT_TASKS:
                game_data = player.get_game(game)
                if not game_data:
                    continue
                valid_sessions = 0
                for sess in game_data.sessions.values():
                    if fig8.count_valid_trials(sess, config) >= min_samples:
                        valid_sessions += 1
                max_raw_sessions = max(max_raw_sessions, valid_sessions)
        reliability_reason[pid] = (
            "too_many_outliers" if max_raw_sessions >= 2 else "insufficient_trials"
        )

    reasons_rows = []
    all_dropouts = sorted(set(parity_dropouts) | set(reliability_dropouts))
    for pid in all_dropouts:
        row = {
            "PID": pid,
            "parity_reason": parity_reason.get(pid, "NA"),
            "reliability_reason": reliability_reason.get(pid, "NA"),
            "analysis_dropout": pid in ((pair_ids | test_retest_ids) - (parity_all_pids | reliability_pids)),
        }
        reasons_rows.append(row)
    reasons_df = pd.DataFrame(reasons_rows)
    reasons_df.to_csv(OUTPUT_DIR / "QC_Dropout_Reasons.csv", index=False)

    insufficient_rows = []
    for pid, reason in parity_reason.items():
        if reason != "insufficient_trials":
            continue
        sub = parity_qc[parity_qc["PID"] == pid]
        insufficient_rows.append({
            "PID": pid,
            "dropout_type": "parity_qc",
            "reason": reason,
            "raw_trials_total": int(sub["raw_trials"].sum()),
            "filtered_trials_total": int(sub["filtered_trials"].sum()),
            "max_raw_trials_any_game": int(sub["raw_trials"].max()),
            "max_filtered_trials_any_game": int(sub["filtered_trials"].max()),
            "max_raw_valid_sessions": "NA",
            "max_filtered_sessions": "NA",
        })
    reliability_qc = dropout_detail_df[dropout_detail_df["dropout_type"] == "reliability_qc"]
    for pid, reason in reliability_reason.items():
        if reason != "insufficient_trials":
            continue
        sub = reliability_qc[reliability_qc["PID"] == pid]
        max_raw_sessions = 0
        player = manager.get_player(pid)
        if player:
            for game in MC_RT_TASKS:
                game_data = player.get_game(game)
                if not game_data:
                    continue
                valid_sessions = 0
                for sess in game_data.sessions.values():
                    if fig8.count_valid_trials(sess, config) >= min_samples:
                        valid_sessions += 1
                max_raw_sessions = max(max_raw_sessions, valid_sessions)
        insufficient_rows.append({
            "PID": pid,
            "dropout_type": "reliability_qc",
            "reason": reason,
            "raw_trials_total": int(sub["raw_trials"].sum()),
            "filtered_trials_total": int(sub["filtered_trials"].sum()),
            "max_raw_trials_any_game": int(sub["raw_trials"].max()) if not sub.empty else 0,
            "max_filtered_trials_any_game": int(sub["filtered_trials"].max()) if not sub.empty else 0,
            "max_raw_valid_sessions": int(max_raw_sessions),
            "max_filtered_sessions": int(sub["sessions_kept"].max()) if not sub.empty else 0,
        })
    insufficient_df = pd.DataFrame(insufficient_rows)
    insufficient_df.to_csv(OUTPUT_DIR / "QC_Dropout_Insufficient_Trials.csv", index=False)

    # Additional breakdown: split insufficient-trial totals by NIH vs PD tasks
    insuff_side_rows = []
    parity_insufficient = {
        pid for pid, reason in parity_reason.items() if reason == "insufficient_trials"
    }
    for pid in sorted(parity_insufficient):
        sub = parity_qc[parity_qc["PID"] == pid]
        raw_nih_total = int(sub[sub["game"].isin(NIH_PARITY_TASKS)]["raw_trials"].sum())
        raw_pd_total = int(sub[sub["game"].isin(PD_PARITY_TASKS)]["raw_trials"].sum())
        filt_nih_total = int(sub[sub["game"].isin(NIH_PARITY_TASKS)]["filtered_trials"].sum())
        filt_pd_total = int(sub[sub["game"].isin(PD_PARITY_TASKS)]["filtered_trials"].sum())
        missing_side = "none"
        if raw_nih_total == 0 and raw_pd_total == 0:
            missing_side = "no_trials"
        elif raw_nih_total == 0:
            missing_side = "no_nih"
        elif raw_pd_total == 0:
            missing_side = "no_pd"
        insuff_side_rows.append({
            "PID": pid,
            "dropout_type": "parity_qc",
            "reason": "insufficient_trials",
            "raw_trials_total": int(sub["raw_trials"].sum()),
            "filtered_trials_total": int(sub["filtered_trials"].sum()),
            "raw_trials_nih": raw_nih_total,
            "raw_trials_pd": raw_pd_total,
            "filtered_trials_nih": filt_nih_total,
            "filtered_trials_pd": filt_pd_total,
            "missing_side": missing_side,
        })

    reliability_insufficient = {
        pid for pid, reason in reliability_reason.items() if reason == "insufficient_trials"
    }
    for pid in sorted(reliability_insufficient):
        sub = reliability_qc[reliability_qc["PID"] == pid]
        raw_pd_total = int(sub["raw_trials"].sum())
        filt_pd_total = int(sub["filtered_trials"].sum())
        max_raw_sessions = 0
        player = manager.get_player(pid)
        if player:
            for game in MC_RT_TASKS:
                game_data = player.get_game(game)
                if not game_data:
                    continue
                valid_sessions = 0
                for sess in game_data.sessions.values():
                    if fig8.count_valid_trials(sess, config) >= min_samples:
                        valid_sessions += 1
                max_raw_sessions = max(max_raw_sessions, valid_sessions)
        insuff_side_rows.append({
            "PID": pid,
            "dropout_type": "reliability_qc",
            "reason": "insufficient_trials",
            "raw_trials_total": raw_pd_total,
            "filtered_trials_total": filt_pd_total,
            "raw_trials_nih": 0,
            "raw_trials_pd": raw_pd_total,
            "filtered_trials_nih": 0,
            "filtered_trials_pd": filt_pd_total,
            "missing_side": "no_second_session",
            "max_raw_valid_sessions": int(max_raw_sessions),
            "max_filtered_sessions": int(sub["sessions_kept"].max()) if not sub.empty else 0,
        })
    insuff_side_df = pd.DataFrame(insuff_side_rows)
    insuff_side_df.to_csv(
        OUTPUT_DIR / "QC_Dropout_Insufficient_BySide.csv", index=False
    )

    # S8: First valid session per task (parity) and first valid session pair (retest)
    df_wide_rt_first = build_parity_wide_df_first_session(manager, config, fig6)
    df_wide_grt_first = build_parity_wide_df_first_session(manager, config, fig7)
    test_retest_rt_first = collect_test_retest_pairs(manager, config, fig8)
    test_retest_grt_first = collect_test_retest_pairs(manager, config, fig9)
    df_wide_rt_first = df_wide_rt_first[df_wide_rt_first["PID"].isin(analysis_ids)].copy()
    df_wide_grt_first = df_wide_grt_first[df_wide_grt_first["PID"].isin(analysis_ids)].copy()
    test_retest_rt_first = {g: df[df["PID"].isin(analysis_ids)].copy() for g, df in test_retest_rt_first.items()}
    test_retest_grt_first = {g: df[df["PID"].isin(analysis_ids)].copy() for g, df in test_retest_grt_first.items()}

    s8_parity_rt = {}
    s8_parity_grt = {}
    for nih_task, mc_task, label in PAIR_LABELS:
        s8_parity_rt[label] = pearson_corr(
            df_wide_rt_first, f"{nih_task}_RT", f"{mc_task}_RT"
        )
        s8_parity_grt[label] = pearson_corr(
            df_wide_grt_first, f"{nih_task}_RT", f"{mc_task}_RT"
        )

    s8_retest_rt = {}
    s8_retest_grt = {}
    for game, df in test_retest_rt_first.items():
        if df.empty:
            s8_retest_rt[game] = {"r": np.nan, "p": np.nan, "n": 0}
        else:
            s8_retest_rt[game] = pearson_corr(df, "Session1", "Session2")
    for game, df in test_retest_grt_first.items():
        if df.empty:
            s8_retest_grt[game] = {"r": np.nan, "p": np.nan, "n": 0}
        else:
            s8_retest_grt[game] = pearson_corr(df, "Session1", "Session2")

    # S9: Engagement (parity cohort and retest cohort only)
    pd_games = ["NETHER_KNIGHT", "DOOR_DECIPHER", "BARNYARD_BLAST", "BUILD_MASTER"]
    nih_games = [
        "Pattern Comparison Processing Speed",
        "Dimensional Change Card Sort",
        "Flanker Inhibitory Control and Attention",
        "List Sorting Working Memory",
    ]
    s9_engagement_parity = compute_engagement_subgroups(
        manager,
        parity_all_pids,
        pd_games,
        nih_games,
    )
    s9_engagement_retest = compute_engagement_subgroups(
        manager,
        reliability_pids,
        pd_games,
        [],
    )
    s9_sequence = compute_engagement_sequence(
        manager,
        analysis_ids,
        pd_games,
        nih_games,
    )
    s9_optional = compute_optional_engagement(
        df_wide_rt,
        bm_lswm_pids,
        parity_all_pids,
        test_retest_rt,
        reliability_pids,
    )
    s9_unpaired_pd = compute_parity_unpaired_pd(
        manager,
        parity_all_pids,
        df_wide_rt,
        bm_lswm_df,
    )
    s9_optional_sessions = compute_parity_optional_sessions(
        manager,
        parity_all_pids,
        pd_games,
        nih_games,
    )
    s9_retest_optional_repeats = compute_retest_optional_repeats(
        manager,
        reliability_pids,
        pd_games,
    )

    # S9: Trial-matched robustness and all-session parity correlations (RT pairs)
    trial_lists = collect_first_session_trials(
        manager,
        config,
        fig6,
        NIH_RT_TASKS + MC_RT_TASKS,
    )
    s9_trial_matched = compute_trial_matched_correlations(trial_lists, PAIR_LABELS)

    df_wide_rt_all = build_parity_wide_df(manager, config, fig6)
    df_wide_rt_all = df_wide_rt_all[df_wide_rt_all["PID"].isin(analysis_ids)].copy()
    s9_all_sessions_rt = {}
    for nih_task, mc_task, label in PAIR_LABELS:
        s9_all_sessions_rt[label] = pearson_corr(
            df_wide_rt_all, f"{nih_task}_RT", f"{mc_task}_RT"
        )

    # S9: outlier listing (case-by-case)
    outlier_rows = []
    for cohort_label, outliers in (
        ("parity", s9_engagement_parity.get("outliers", {})),
        ("retest", s9_engagement_retest.get("outliers", {})),
    ):
        for group, metrics in outliers.items():
            for metric, stats in metrics.items():
                for entry in stats.get("outliers", []):
                    outlier_rows.append(
                        {
                            "Cohort": cohort_label,
                            "Group": group,
                            "Metric": metric,
                            "PID": entry["PID"],
                            "Value": entry["value"],
                            "Q1": stats.get("q1"),
                            "Q3": stats.get("q3"),
                            "IQR": stats.get("iqr"),
                            "Lower": stats.get("lower"),
                            "Upper": stats.get("upper"),
                        }
                    )
    outlier_df = pd.DataFrame(outlier_rows)
    outlier_path = OUTPUT_DIR / "S9_Engagement_Outliers.csv"
    outlier_df.to_csv(outlier_path, index=False)
    outlier_pids = sorted(outlier_df["PID"].unique()) if not outlier_df.empty else []
    outlier_has_nih = bool(
        outlier_df["Metric"].str.startswith("nih_").any() if not outlier_df.empty else False
    )
    outlier_cases = []
    if not outlier_df.empty:
        for pid, sub in outlier_df.groupby("PID"):
            group = sub["Group"].iloc[0]
            cohort = sub["Cohort"].iloc[0]
            pd_sess = sub.loc[sub["Metric"] == "pd_sessions", "Value"]
            pd_trials = sub.loc[sub["Metric"] == "pd_trials", "Value"]
            if pd_sess.empty or pd_trials.empty:
                continue
            outlier_cases.append(
                {
                    "cohort": cohort,
                    "group": "both-task" if group == "both" else "PixelDOPA-only",
                    "pid": pid,
                    "pd_sessions": int(pd_sess.iloc[0]),
                    "pd_trials": int(pd_trials.iloc[0]),
                }
            )

    # Panel-level demographics + trial counts for supplementary reporting
    trial_counts_rt = compute_trial_counts_by_game(
        manager,
        config,
        fig6,
        NIH_RT_TASKS + MC_RT_TASKS,
    )
    trial_counts_grt = compute_trial_counts_by_game(
        manager,
        config,
        fig7,
        NIH_RT_TASKS + MC_RT_TASKS,
    )
    retest_trial_counts_rt = collect_test_retest_trial_counts(manager, config, fig8)
    retest_trial_counts_grt = collect_test_retest_trial_counts(manager, config, fig9)
    bm_lswm_trial_counts = compute_bm_lswm_trial_counts(manager, fig10)
    panel_demographics_rows = build_panel_demographics_table(
        demo_df,
        df_wide_rt,
        df_wide_grt,
        test_retest_rt,
        test_retest_grt,
        bm_lswm_df,
        trial_counts_rt,
        trial_counts_grt,
        retest_trial_counts_rt,
        retest_trial_counts_grt,
        bm_lswm_trial_counts,
    )
    panel_df = pd.DataFrame(panel_demographics_rows)
    for col in ["age_min", "age_max"]:
        if col in panel_df.columns:
            panel_df[col] = panel_df[col].round(0).astype("Int64")
    panel_pub = pd.DataFrame(
        {
            "Figure": panel_df["figure"].apply(format_figure_label),
            "Panel": panel_df.apply(lambda r: format_panel_label(r["figure"], r["panel"]), axis=1),
            "N": panel_df["n"].astype("Int64"),
            "Age mean": panel_df["age_mean"].apply(
                lambda v: "NA" if pd.isna(v) else format_float(float(v), 2)
            ),
            "Age SD": panel_df["age_sd"].apply(
                lambda v: "NA" if pd.isna(v) else format_float(float(v), 2)
            ),
            "PD trials mean": panel_df["pd_trial_mean"].apply(
                lambda v: "NA" if pd.isna(v) else format_float(float(v), 2)
            ),
            "PD trials SD": panel_df["pd_trial_sd"].apply(
                lambda v: "NA" if pd.isna(v) else format_float(float(v), 2)
            ),
            "NIH trials mean": panel_df["nih_trial_mean"].apply(
                lambda v: "NA" if pd.isna(v) else format_float(float(v), 2)
            ),
            "NIH trials SD": panel_df["nih_trial_sd"].apply(
                lambda v: "NA" if pd.isna(v) else format_float(float(v), 2)
            ),
            "Female": panel_df["female"].astype("Int64"),
            "Male": panel_df["male"].astype("Int64"),
            "Epilepsy": panel_df["epilepsy_n"].astype("Int64"),
            "Medicated": panel_df["med_on_n"].astype("Int64"),
        }
    )
    fig_order = {"Fig 6": 6, "Fig 7": 7, "Fig 8": 8, "Fig 9": 9, "Fig 10": 10}
    panel_pub["_fig_order"] = panel_pub["Figure"].map(fig_order).fillna(999)
    panel_pub = panel_pub.sort_values(by=["_fig_order", "Panel"]).drop(columns=["_fig_order"])
    panel_table_path = OUTPUT_DIR / "Supplementary_Panel_Demographics_Table.csv"
    panel_pub.to_csv(
        panel_table_path,
        index=False,
        na_rep="NA",
    )

    # Compile results
    results = {
        "S1": {
            "enrollment_n": int(len(demo_df)),
            "consented_n": int(len(consented_ids)),
            "analysis_n": int(len(analysis_ids)),
            "parity_only_n": int(len(analysis_a_only_ids)),
            "reliability_only_n": int(len(analysis_b_only_ids)),
            "both_n": int(len(analysis_both_ids)),
            "parity_eligible_n": int(len(pair_ids)),
            "reliability_eligible_n": int(len(test_retest_ids)),
            "parity_qc_n": int(len(parity_all_pids)),
            "parity_rt_qc_n": int(len(parity_rt_pids)),
            "parity_bm_qc_n": int(len(bm_lswm_pids)),
            "other_study_only_n": int(len(other_study_only_ids)),
            "pd_nonuseful_n": int(len(pd_nonuseful_ids)),
            "no_data_n": int(len(set(demo_df[DEMOGRAPHICS_PID_COL]) - set(consented_ids))),
            "demographics": demographics_summary,
        },
        "S2": {
            "parity_cohort_n": int(len(parity_rt_pids)),
            "parity_all_cohort_n": int(len(parity_all_pids)),
            "parity_bm_cohort_n": int(len(bm_lswm_pids)),
            "parity_epilepsy_n": parity_epilepsy_n,
            "parity_no_epilepsy_n": parity_no_epilepsy_n,
            "parity_medicated_n": parity_medicated_n,
            "parity_all_epilepsy_n": parity_all_epilepsy_n,
            "parity_all_no_epilepsy_n": parity_all_no_epilepsy_n,
            "parity_all_medicated_n": parity_all_medicated_n,
            "reliability_cohort_n": int(len(reliability_pids)),
            "reliability_epilepsy_n": reliability_epilepsy_n,
            "reliability_no_epilepsy_n": reliability_no_epilepsy_n,
            "reliability_medicated_n": reliability_medicated_n,
            "parity_adjusted": s2_parity_adjusted,
            "bm_lswm_adjusted": s2_bm_lswm_adj,
            "reliability_adjusted": s2_reliability_adjusted,
        },
        "S3": {
            "experience_rt": s3_experience_rt,
            "experience_grt": s3_experience_grt,
            "experience_bm": s3_bm_experience,
            "retest_rt_adjusted": s3_retest_rt_adj,
            "retest_grt_adjusted": s3_retest_grt_adj,
            "parity_rt_adjusted": s3_parity_rt_adj,
            "parity_grt_adjusted": s3_parity_grt_adj,
            "bm_lswm_adjusted": s3_bm_lswm_adj,
        },
        "S4": {
            "parity_raw": s4_parity_raw,
            "bm_lswm": s4_bm_lswm,
            "required_n_r_0p30_power_0p80": s4_required_n,
        },
        "S5": {
            "rt_completion": s5_completion_rt,
            "all_completion": s5_completion_all,
            "pd_dropout_rates": s5_pd_dropout,
            "admin_order_pd": s5_admin_order_pd,
            "pd_order_stats": s5_pd_order_stats,
            "parity_exclusions": s5_parity_exclusions,
        },
        "S6": s6_intervals,
        "S7": {
            "panel_table": str(panel_table_path),
        },
        "S8": {
            "engagement_parity": s9_engagement_parity,
            "engagement_retest": s9_engagement_retest,
            "sequence": s9_sequence,
            "optional": s9_optional,
            "outliers_path": str(outlier_path),
            "outlier_pids": outlier_pids,
            "outlier_has_nih": outlier_has_nih,
            "outlier_cases": outlier_cases,
            "unpaired_pd": s9_unpaired_pd,
            "optional_sessions": s9_optional_sessions,
            "retest_optional_repeats": s9_retest_optional_repeats,
        },
        "S9": {
            "trial_matched": s9_trial_matched,
            "all_sessions_rt": s9_all_sessions_rt,
        },
        "panel_demographics": panel_demographics_rows,
    }

    json_path = OUTPUT_DIR / "Supplementary_S1-S6_stats.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # Build a filled-in text draft
    s1 = results["S1"]
    s2 = results["S2"]
    demo = s1["demographics"]
    epilepsy_types = demo["epilepsy_types"]
    epilepsy_n = demo["epilepsy"]["n"]
    seizure_n = demo["seizure"]["n"]

    text_lines = []
    text_lines.append("Supplemental Material")
    text_lines.append("S1. Participant Demographics")

    enrollment_total = config.get("enrollment_total", None)
    study_months = config.get("study_period_months", None)
    server_failures = config.get("server_failures", 0)
    consent_dropouts = config.get("consent_dropouts", 0)
    outlier_exclusions = config.get("outlier_exclusions", 0)
    if enrollment_total is None:
        enrollment_total = s1["analysis_n"] + server_failures + consent_dropouts + outlier_exclusions
    cohort_pre_outlier = enrollment_total - server_failures - consent_dropouts

    text_lines.append(
        f"The full enrollment pool for this study comprised {format_int(enrollment_total)} individuals "
        "admitted to the EEG Monitoring Unit over the study period of "
        f"{format_int(study_months) if study_months is not None else 'NA'} months. "
        f"Server failures left {format_int(server_failures)} participants unable to be processed, and "
        f"{format_int(consent_dropouts)} participants dropped out after consenting. The remaining "
        f"{format_int(cohort_pre_outlier)} define the analysis cohort used throughout. "
        f"{format_int(outlier_exclusions)} participants had data excluded due to extreme outlier detection."
    )
    text_lines.append(
        f"Study 1 gathered a convergence-only cohort ({format_int(s1['parity_only_n'])}) comprised participants "
        "who completed at least one NIHT task and its corresponding pD minigame. Study 2 gathered a "
        f"reliability-only ({format_int(s1['reliability_only_n'])}) cohort, comprised of participants who "
        "completed two or more sessions of at least one pD minigame. A cohort of "
        f"{format_int(s1['both_n'])} participants managed to complete both Study 1 and Study 2."
    )
    text_lines.append(
        f"Across the analysis cohort (n = {format_int(s1['analysis_n'])}), participants ranged in age from "
        f"{format_int(demo['age']['min'])} to {format_int(demo['age']['max'])} years "
        f"(M = {format_float(demo['age']['mean'], 1)}, SD = {format_float(demo['age']['sd'], 1)}), "
        f"with {format_pct(demo['sex']['female_n'], s1['analysis_n'])}% female. Of participants in the analysis "
        f"cohort, {format_pct(epilepsy_n, s1['analysis_n'])}% ({epilepsy_n}/{s1['analysis_n']}) had a previous "
        "diagnosis of epilepsy. Among those with epilepsy, "
        f"{format_pct(demo['medicated']['n'], demo['medicated']['denom'])}% "
        f"({demo['medicated']['n']}/{demo['medicated']['denom']}) were medicated during their hospital stay. "
        "Epilepsy subtypes included unspecified "
        f"({format_pct(epilepsy_types.get('unspecified', 0), epilepsy_n)}%), intractable "
        f"({format_pct(epilepsy_types.get('intractable', 0), epilepsy_n)}%), generalized "
        f"({format_pct(epilepsy_types.get('generalized', 0), epilepsy_n)}%), and other focal or mixed "
        f"presentations ({format_pct(epilepsy_types.get('other', 0), epilepsy_n)}%). The most common "
        f"comorbid diagnosis was ADHD (n = {demo['comorbidities']['adhd']}), followed by migraine "
        f"(n = {demo['comorbidities']['migraine']})."
    )
    mc_10plus = demo.get("minecraft_10plus_n", 0)
    text_lines.append(
        "Minecraft experience was assessed via self-reported familiarity on a 1–10 scale and hours played "
        "per week from 0–10+. "
        f"Only {format_int(mc_10plus)} participants selected 10+ categories, and these responses were coded "
        "as 10. Among participants with available data in the analysis cohort "
        f"(n = {format_int(demo['minecraft_knowledge']['n'])}), mean familiarity was "
        f"{format_float(demo['minecraft_knowledge']['mean'], 1)} "
        f"(SD = {format_float(demo['minecraft_knowledge']['sd'], 1)}, range "
        f"{format_float(demo['minecraft_knowledge']['min'], 1)}–"
        f"{format_float(demo['minecraft_knowledge']['max'], 1)}), and mean hours per week was "
        f"{format_float(demo['minecraft_hours']['mean'], 1)} "
        f"(SD = {format_float(demo['minecraft_hours']['sd'], 1)}, range "
        f"{format_float(demo['minecraft_hours']['min'], 1)}–"
        f"{format_float(demo['minecraft_hours']['max'], 1)})."
    )
    text_lines.append(
        f"Hospital stays ranged from {format_int(demo['hospital_stay']['min'])} to "
        f"{format_int(demo['hospital_stay']['max'])} nights (median = "
        f"{format_float(demo['hospital_stay']['median'], 1)}, mean = "
        f"{format_float(demo['hospital_stay']['mean'], 1)}). A total of {format_int(seizure_n)} "
        f"participants ({format_pct(seizure_n, s1['analysis_n'])}%) experienced a seizure during EEG "
        "monitoring, but no peri-seizure behavioral data are included in this study."
    )

    # S2
    s2 = results["S2"]
    text_lines.append("S2. Effects of Epilepsy and Medication Status")
    text_lines.append(
        "To evaluate whether clinical characteristics confounded the primary findings, we computed "
        "covariate-adjusted correlations after removing variance associated with epilepsy status (yes/no) "
        "and medication status (on/off)."
    )
    text_lines.append("Study 1: NIHT–pD convergence")
    bm_adj = s2.get("bm_lswm_adjusted", {})
    lswm_best = None
    for form_key, res in bm_adj.items():
        if res and (lswm_best is None or res["r"] > lswm_best["r"]):
            lswm_best = res
    text_lines.append(
        f"In the convergence cohort (n = {format_int(s2['parity_all_cohort_n'])}), "
        f"{format_int(s2['parity_all_epilepsy_n'])} participants had a previous diagnosis of epilepsy and "
        f"{format_int(s2['parity_all_no_epilepsy_n'])} did not. Of those with epilepsy, "
        f"{format_int(s2['parity_all_medicated_n'])} were medicated during their stay. "
        "Adjusted correlations were not meaningfully affected: "
        f"PCPS–NK r = {format_float(s2['parity_adjusted']['PCPS-Nether Knight']['r'], 2)} "
        f"(p = {format_p(s2['parity_adjusted']['PCPS-Nether Knight']['p'])}, "
        f"n = {format_int(s2['parity_adjusted']['PCPS-Nether Knight']['n'])}); "
        f"DCCS–DD r = {format_float(s2['parity_adjusted']['DCCS-Door Decipher']['r'], 2)} "
        f"(p = {format_p(s2['parity_adjusted']['DCCS-Door Decipher']['p'])}, "
        f"n = {format_int(s2['parity_adjusted']['DCCS-Door Decipher']['n'])}); "
        f"FICA–BB r = {format_float(s2['parity_adjusted']['FICA-Barnyard Blast']['r'], 2)} "
        f"(p = {format_p(s2['parity_adjusted']['FICA-Barnyard Blast']['p'])}, "
        f"n = {format_int(s2['parity_adjusted']['FICA-Barnyard Blast']['n'])}); "
        f"LSWM–RR r = {format_float(lswm_best['r'], 2) if lswm_best else 'NA'} "
        f"(p = {format_p(lswm_best['p']) if lswm_best else 'NA'}, "
        f"n = {format_int(lswm_best['n']) if lswm_best else 0}). "
        "The FICA–BB relationship fell slightly below the traditional significance threshold after "
        "adjustment, consistent with its smaller observed effect size."
    )
    text_lines.append("Study 2: pD–pD Reliability")
    text_lines.append(
        f"In the reliability cohort (n = {format_int(s2['reliability_cohort_n'])}), "
        f"{format_int(s2['reliability_epilepsy_n'])} participants had a previous diagnosis of epilepsy "
        f"and {format_int(s2['reliability_no_epilepsy_n'])} did not. Of those with epilepsy, "
        f"{format_int(s2['reliability_medicated_n'])} were medicated. Covariate-adjusted test-retest "
        "correlations between Session 1 and Session 2 outcomes remained strong "
        f"NK r = {format_float(s2['reliability_adjusted']['NETHER_KNIGHT']['r'], 2)} "
        f"(p = {format_p(s2['reliability_adjusted']['NETHER_KNIGHT']['p'])}, "
        f"n = {format_int(s2['reliability_adjusted']['NETHER_KNIGHT']['n'])}); "
        f"DD r = {format_float(s2['reliability_adjusted']['DOOR_DECIPHER']['r'], 2)} "
        f"(p = {format_p(s2['reliability_adjusted']['DOOR_DECIPHER']['p'])}, "
        f"n = {format_int(s2['reliability_adjusted']['DOOR_DECIPHER']['n'])}); "
        f"BB r = {format_float(s2['reliability_adjusted']['BARNYARD_BLAST']['r'], 2)} "
        f"(p = {format_p(s2['reliability_adjusted']['BARNYARD_BLAST']['p'])}, "
        f"n = {format_int(s2['reliability_adjusted']['BARNYARD_BLAST']['n'])})."
    )

    # S3
    s3 = results["S3"]
    text_lines.append("S3. Effects of Minecraft Experience")
    text_lines.append(
        "A primary concern was that Minecraft experience could differentially influence pD performance "
        "compared to NIHT performance, confounding convergent validity."
    )
    rt_vals = [row["r"] for row in s3["experience_rt"]]
    rt_pvals = [row["p"] for row in s3["experience_rt"]]
    grt_vals = [row["r"] for row in s3["experience_grt"]]
    grt_pvals = [row["p"] for row in s3["experience_grt"]]
    rt_rmin, rt_rmax = range_non_nan(rt_vals)
    grt_rmin, grt_rmax = range_non_nan(grt_vals)
    rt_pmax = range_non_nan(rt_pvals)[1]
    grt_pmax = range_non_nan(grt_pvals)[1]
    exp_ns = [row["n"] for row in s3["experience_rt"]] + [row["n"] for row in s3["experience_grt"]]
    exp_nmin, exp_nmax = range_non_nan(exp_ns)
    bm_rmin, bm_rmax = range_non_nan([row["r"] for row in s3["experience_bm"]])
    bm_pmax = range_non_nan([row["p"] for row in s3["experience_bm"]])[1]
    text_lines.append(
        "Experience and pD Performance"
    )
    text_lines.append(
        f"Across participants with experience data (n = {format_int(exp_nmin)}–"
        f"{format_int(exp_nmax)}), overall pD performance showed no significant association with "
        "Minecraft familiarity or hours of gameplay per week. "
        f"For mean RT: r = {format_float(rt_rmin, 2)} to {format_float(rt_rmax, 2)} "
        f"(p >= {format_p(rt_pmax)}). "
        f"For mean gRT: r = {format_float(grt_rmin, 2)} to {format_float(grt_rmax, 2)} "
        f"(p >= {format_p(grt_pmax)}). "
        f"For working memory threshold: r = {format_float(bm_rmin, 2)} to {format_float(bm_rmax, 2)} "
        f"(p >= {format_p(bm_pmax)})."
    )
    rt_parity_vals = [v["r"] for v in s3["parity_rt_adjusted"].values()]
    grt_parity_vals = [v["r"] for v in s3["parity_grt_adjusted"].values()]
    rt_parity_pvals = [v["p"] for v in s3["parity_rt_adjusted"].values()]
    grt_parity_pvals = [v["p"] for v in s3["parity_grt_adjusted"].values()]
    rt_parity_rmin, rt_parity_rmax = range_non_nan(rt_parity_vals)
    grt_parity_rmin, grt_parity_rmax = range_non_nan(grt_parity_vals)
    parity_pvals = rt_parity_pvals + grt_parity_pvals
    parity_pmin, parity_pmax = range_non_nan(parity_pvals)
    parity_ns = [v["n"] for v in s3["parity_rt_adjusted"].values() if v["n"] > 0] + [
        v["n"] for v in s3["parity_grt_adjusted"].values() if v["n"] > 0
    ]
    parity_nmin, parity_nmax = range_non_nan(parity_ns)
    bm_adj_vals = [v["r"] for v in s3["bm_lswm_adjusted"].values()] if s3["bm_lswm_adjusted"] else []
    bm_adj_pvals = [v["p"] for v in s3["bm_lswm_adjusted"].values()] if s3["bm_lswm_adjusted"] else []
    bm_rmin, bm_rmax = range_non_nan(bm_adj_vals)
    text_lines.append("Study 1: Experience-Adjusted NIHT–pD convergence")
    text_lines.append(
        f"The convergence cohort with available experience data was limited (n = {format_int(parity_nmin)}–"
        f"{format_int(parity_nmax)}), but adjusted correlations remained directionally consistent: "
        f"RT r = {format_float(rt_parity_rmin, 2)} to {format_float(rt_parity_rmax, 2)}; "
        f"gRT r = {format_float(grt_parity_rmin, 2)} to {format_float(grt_parity_rmax, 2)} "
        f"(p = {format_p(parity_pmin)} to {format_p(parity_pmax)}); "
        f"working memory threshold r = {format_float(bm_rmin, 2)} to {format_float(bm_rmax, 2)} "
        f"(p <= {format_p(range_non_nan(bm_adj_pvals)[1])}). The data collected therefore do not support the "
        "hypothesis that Minecraft experience contributes significantly toward explaining NIHT–pD convergence."
    )
    rt_adj_vals = [v["r"] for v in s3["retest_rt_adjusted"].values()]
    grt_adj_vals = [v["r"] for v in s3["retest_grt_adjusted"].values()]
    rt_adj_rmin, rt_adj_rmax = range_non_nan(rt_adj_vals)
    grt_adj_rmin, grt_adj_rmax = range_non_nan(grt_adj_vals)
    rt_adj_ns = [v["n"] for v in s3["retest_rt_adjusted"].values() if v["n"] > 0]
    grt_adj_ns = [v["n"] for v in s3["retest_grt_adjusted"].values() if v["n"] > 0]
    adj_ns = rt_adj_ns + grt_adj_ns
    adj_pvals = (
        [v["p"] for v in s3["retest_rt_adjusted"].values() if not np.isnan(v["p"])]
        + [v["p"] for v in s3["retest_grt_adjusted"].values() if not np.isnan(v["p"])]
    )
    adj_pmax = range_non_nan(adj_pvals)[1]
    text_lines.append("Study 2: Experience-Adjusted Test-Retest Reliability")
    text_lines.append(
        "Covariate-adjusted correlations between Session 1 and Session 2 outcomes, after residualizing on "
        "self-reported familiarity and hours played per week, remained strong: "
        f"RT r = {format_float(rt_adj_rmin, 2)} to {format_float(rt_adj_rmax, 2)}; "
        f"gRT r = {format_float(grt_adj_rmin, 2)} to {format_float(grt_adj_rmax, 2)} "
        f"(n = {min(adj_ns) if adj_ns else 0}–{max(adj_ns) if adj_ns else 0}, "
        f"p <= {format_p(adj_pmax)})."
    )

    # S4
    s4 = results["S4"]
    parity_powers = [v["power"] for v in s4["parity_raw"].values()]
    parity_bfs = [v["bf10"] for v in s4["parity_raw"].values()]
    wm_bfs = [v["bf10"] for v in s4["bm_lswm"].values()] if s4["bm_lswm"] else []
    power_min, power_max = range_non_nan(parity_powers)
    bf_min, bf_max = range_non_nan(parity_bfs)
    wm_bf_min, wm_bf_max = range_non_nan(wm_bfs)
    effect_rs = [v["r"] for v in s4["parity_raw"].values() if v["n"] > 0]
    effect_ns = [v["n"] for v in s4["parity_raw"].values() if v["n"] > 0]
    if s4.get("bm_lswm"):
        effect_rs += [v["r"] for v in s4["bm_lswm"].values() if v["n"] > 0]
        effect_ns += [v["n"] for v in s4["bm_lswm"].values() if v["n"] > 0]
    r_min, r_max = range_non_nan(effect_rs)
    n_min, n_max = range_non_nan(effect_ns)
    text_lines.append("S4. Power Analysis")
    text_lines.append(
        "Given the observed NIHT–pD effect sizes (r = "
        f"{format_float(r_min, 2)} to {format_float(r_max, 2)}, "
        f"n = {format_int(n_min)} to {format_int(n_max)}), post-hoc power ranged from "
        f"{format_float(power_min, 2)} to {format_float(power_max, 2)} (alpha = 0.05, two-tailed). "
        "Bayes Factors provided convergent evidence: BF10 = "
        f"{format_float(bf_min, 2)} to {format_float(bf_max, 2)} for RT-based correlations; "
        f"BF10 = {format_float(wm_bf_min, 2)} to {format_float(wm_bf_max, 2)} for working memory threshold "
        "correlations. Detecting medium effects (r ≈ 0.30) with 80% power would require approximately "
        f"{format_int(s4['required_n_r_0p30_power_0p80'])} participants per task pair."
    )

    # S5
    s5 = results["S5"]
    s5_all = s5["all_completion"]
    pd_dropout_rates = s5.get("pd_dropout_rates", {})
    admin_pd = s5.get("admin_order_pd", {})
    pd_dropout_text = ""
    admin_text = ""
    if pd_dropout_rates:
        dd = pd_dropout_rates.get("DOOR_DECIPHER", np.nan)
        nk = pd_dropout_rates.get("NETHER_KNIGHT", np.nan)
        pd_dropout_text = (
            f"In the analysis cohort (n = {format_int(s1['analysis_n'])}), DD showed the highest dropout "
            f"rate ({format_float(dd, 2)}%) compared with the lowest dropout rate, NK "
            f"({format_float(nk, 2)}%)."
        )
    if admin_pd:
        pair_stats = admin_pd.get("pair_stats", {})
        dd_after_nk = pair_stats.get("DOOR_DECIPHER_after_NETHER_KNIGHT", {})
        dd_after_bb = pair_stats.get("DOOR_DECIPHER_after_BARNYARD_BLAST", {})
        dd_after_rr = pair_stats.get("DOOR_DECIPHER_after_BUILD_MASTER", {})
        pd_order_stats = s5.get("pd_order_stats", {})
        dd_rank = pd_order_stats.get("DOOR_DECIPHER", {}).get("median_rank", np.nan)
        nk_rank = pd_order_stats.get("NETHER_KNIGHT", {}).get("median_rank", np.nan)
        admin_text = (
            "Ordering across pD tasks showed DD occurred last most frequently. Specifically, it came after "
            f"NK in {format_float(dd_after_nk.get('pct', np.nan), 2)}% (n = {format_int(dd_after_nk.get('n', 0))}), "
            f"after BB in {format_float(dd_after_bb.get('pct', np.nan), 2)}% (n = {format_int(dd_after_bb.get('n', 0))}), "
            f"and after RR in {format_float(dd_after_rr.get('pct', np.nan), 2)}% (n = {format_int(dd_after_rr.get('n', 0))}), "
            f"and was {format_ordinal(dd_rank)} in median delivery order, while NK was {format_ordinal(nk_rank)}."
        )
    text_lines.append("S5. Task Completion and Selection Effects")
    text_lines.append(
        "Task completion variability resulted primarily from inpatient logistics. In Study 1, "
        f"{format_int(s5_all['cohort_n'])} participants contributed to at least one of the four task pairs, "
        f"and {format_int(s5_all['complete_n'])} completed all four "
        f"({format_float((s5_all['complete_n'] / s5_all['cohort_n'] * 100.0) if s5_all['cohort_n'] else np.nan, 2)}%). "
        "Completers had longer evaluation time (median "
        f"{format_float(s5_all['eval_days_median_complete'], 2)} vs "
        f"{format_float(s5_all['eval_days_median_partial'], 2)} days, p = "
        f"{format_p(s5_all['eval_days_p'])}) than partial completers. "
        f"{pd_dropout_text} {admin_text} "
        "Furthermore, prior Minecraft experience did not predict completion: neither familiarity "
        f"(r = {format_float(s5_all['missingness_corr_knowledge']['r'], 2)}, "
        f"p = {format_p(s5_all['missingness_corr_knowledge']['p'])}) nor hours played "
        f"(r = {format_float(s5_all['missingness_corr_hours']['r'], 2)}, "
        f"p = {format_p(s5_all['missingness_corr_hours']['p'])}) correlated with missingness."
    )

    # S6
    s6 = results["S6"]
    text_lines.append("S6. Test-Retest Interval Effects")
    if s6:
        text_lines.append(
            "Intersession intervals ranged from "
            f"{format_float(s6['interval_min_days'], 4)} to {format_float(s6['interval_max_days'], 2)} days. "
            "Median intersession intervals were computed separately for each same-task test-retest pairing "
            f"(NK, DD, BB) and ranged from {format_float(s6['interval_median_min_days'], 2)} to "
            f"{format_float(s6['interval_median_max_days'], 2)} days. Longer intervals predicted larger RT "
            "change (r = "
            f"{format_float(s6['overall_corr']['r'], 2)}, n = {format_int(s6['overall_pid_n'])} participants "
            f"[{format_int(s6['overall_n'])} pairs], p = {format_p(s6['overall_corr']['p'])}), but this "
            "association weakened for shorter intervals: <1 day, r = "
            f"{format_float(s6['under_1_corr']['r'], 2)} (n = {format_int(s6['under_1_pid_n'])} participants "
            f"[{format_int(s6['under_1_n'])} pairs], p = {format_p(s6['under_1_corr']['p'])}); <0.5 days, "
            f"r = {format_float(s6['under_half_corr']['r'], 2)} (n = {format_int(s6['under_half_pid_n'])} "
            f"participants [{format_int(s6['under_half_n'])} pairs], p = {format_p(s6['under_half_corr']['p'])})."
        )
    else:
        text_lines.append("No test-retest interval data available for RT analyses.")

    # S7
    text_lines.append("")
    text_lines.append("S7. Panel Demographics and Trial Counts")
    text_lines.append(
        "Table S01 summarizes per-panel demographics and trial counts for Figures 6–10, "
        "including age mean/SD, sex, epilepsy status, medication status, and PD/NIH trial "
        "counts (mean and SD)."
    )

    # S8: Self-selected engagement by task platform
    s8 = results.get("S8", {})
    s8_optional_sessions = s8.get("optional_sessions", {})
    s8_retest_optional_repeats = s8.get("retest_optional_repeats", {})
    if s8_optional_sessions and s8_retest_optional_repeats:
        pd_opt = s8_optional_sessions["pd_sessions_optional"]
        pd_total = s8_optional_sessions["pd_sessions_total"]
        nih_opt = s8_optional_sessions["nih_sessions_optional"]
        nih_total = s8_optional_sessions["nih_sessions_total"]
        pd_pct = (pd_opt / pd_total * 100.0) if pd_total else np.nan
        nih_pct = (nih_opt / nih_total * 100.0) if nih_total else np.nan
        rt_opt = s8_retest_optional_repeats["pd_sessions_repeat_optional"]
        rt_total = s8_retest_optional_repeats["pd_sessions_total"]
        rt_pct = (rt_opt / rt_total * 100.0) if rt_total else np.nan

        text_lines.append("")
        text_lines.append("S8. Self-Selected Engagement by Task Platform")
        text_lines.append(
            "In Study 1, we defined the first session a participant completed of each task (e.g., their "
            "first Flanker session, their first List Sorting session) as the target amount for data "
            "collection. Any subsequent sessions of that same task were classified as optional repeats. "
            f"In this Study 1 cohort, {format_int(pd_opt)} of {format_int(pd_total)} PixelDOPA sessions "
            f"({format_float(pd_pct, 2)}%) were optional, compared to {format_int(nih_opt)} of "
            f"{format_int(nih_total)} NIH sessions ({format_float(nih_pct, 2)}%). "
            "In Study 2, two sessions per game was the target amount for data collection. Any subsequent "
            "sessions of that same task were classified as optional repeats, and optional repeats accounted "
            f"for {format_int(rt_opt)} of {format_int(rt_total)} PixelDOPA sessions "
            f"({format_float(rt_pct, 2)}%). The total number of trials obtained in both studies can be "
            "seen in Table S2 and Table S3."
        )

    # S9: Trial-matched and all-session robustness
    s9 = results.get("S9", {})
    s9_trial_matched = s9.get("trial_matched", {})
    s9_all_sessions = s9.get("all_sessions_rt", {})
    if s9_trial_matched:
        text_lines.append("")
        text_lines.append("S9. Trial-Matched and All-Session Robustness")
        text_lines.append(
            "Because trial counts varied slightly between pD and NIHT task pairs, we capped each task pair "
            "at the minimum of the two, with random selection of trials (500 bootstrap draws). "
            "With PCPS–Nether Knight, DCCS–Door Decipher, and FICA–Barnyard Blast yielding "
            f"{format_float(s9_trial_matched['PCPS-Nether Knight']['min_trials_mean'], 2)}, "
            f"{format_float(s9_trial_matched['DCCS-Door Decipher']['min_trials_mean'], 2)}, and "
            f"{format_float(s9_trial_matched['FICA-Barnyard Blast']['min_trials_mean'], 2)} trials per pair "
            "on average, trial-matched correlations remained robust: "
            f"PCPS–Nether Knight r = {format_float(s9_trial_matched['PCPS-Nether Knight']['r_mean'], 2)} "
            f"(95% CI {format_float(s9_trial_matched['PCPS-Nether Knight']['r_ci_low'], 2)}–"
            f"{format_float(s9_trial_matched['PCPS-Nether Knight']['r_ci_high'], 2)}, "
            f"n = {format_int(s9_trial_matched['PCPS-Nether Knight']['n'])}); "
            f"DCCS–Door Decipher r = {format_float(s9_trial_matched['DCCS-Door Decipher']['r_mean'], 2)} "
            f"(95% CI {format_float(s9_trial_matched['DCCS-Door Decipher']['r_ci_low'], 2)}–"
            f"{format_float(s9_trial_matched['DCCS-Door Decipher']['r_ci_high'], 2)}, "
            f"n = {format_int(s9_trial_matched['DCCS-Door Decipher']['n'])}); "
            f"FICA–Barnyard Blast r = {format_float(s9_trial_matched['FICA-Barnyard Blast']['r_mean'], 2)} "
            f"(95% CI {format_float(s9_trial_matched['FICA-Barnyard Blast']['r_ci_low'], 2)}–"
            f"{format_float(s9_trial_matched['FICA-Barnyard Blast']['r_ci_high'], 2)}, "
            f"n = {format_int(s9_trial_matched['FICA-Barnyard Blast']['n'])})."
        )
        if s9_all_sessions:
            text_lines.append(
                "Including all sessions for all task pairs yielded similar effects: "
                f"PCPS–Nether Knight r = {format_float(s9_all_sessions['PCPS-Nether Knight']['r'], 2)} "
                f"(p = {format_p(s9_all_sessions['PCPS-Nether Knight']['p'])}, "
                f"n = {format_int(s9_all_sessions['PCPS-Nether Knight']['n'])}); "
                f"DCCS–Door Decipher r = {format_float(s9_all_sessions['DCCS-Door Decipher']['r'], 2)} "
                f"(p = {format_p(s9_all_sessions['DCCS-Door Decipher']['p'])}, "
                f"n = {format_int(s9_all_sessions['DCCS-Door Decipher']['n'])}); "
                f"FICA–Barnyard Blast r = {format_float(s9_all_sessions['FICA-Barnyard Blast']['r'], 2)} "
                f"(p = {format_p(s9_all_sessions['FICA-Barnyard Blast']['p'])}, "
                f"n = {format_int(s9_all_sessions['FICA-Barnyard Blast']['n'])})."
            )

    txt_path = OUTPUT_DIR / "Supplementary_S1-S9_report.txt"
    with open(txt_path, "w") as f:
        f.write("\n".join(text_lines))

    print(f"Wrote summary JSON to {json_path}")
    print(f"Wrote filled-in draft text to {txt_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
