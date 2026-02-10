#!/usr/bin/env python3
"""
Table2_Study1_RT_gRT_Trials_Sessions_Table.py

Generate a Study 1 (parity cohort) table with RT + gRT QC-only trial/session loss.
NIH tasks are reported as NA for gRT.
"""

import json
import sys
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.data_structures.game_data import GameDataManager


FILTER_TO_DEMOGRAPHICS = True
DEMOGRAPHICS_PATH = project_root / "data" / "demographics" / "MCEEG Demographics - 1-14-26.csv"
DEMOGRAPHICS_PID_COL = "MC-EEG"
CONFIG_PATH = project_root / "cleaning_config.json"
OUTPUT_DIR = project_root / "manuscript-1-figures" / "Tables"
USE_FIRST_SESSION_ONLY = True

NIH_TASKS = [
    "Pattern Comparison Processing Speed",
    "Dimensional Change Card Sort",
    "Flanker Inhibitory Control and Attention",
]
MC_TASKS = [
    "NETHER_KNIGHT",
    "DOOR_DECIPHER",
    "BARNYARD_BLAST",
]

ASSESSMENT_LABELS = {
    "Pattern Comparison Processing Speed": "PCPS",
    "Dimensional Change Card Sort": "DCCS",
    "Flanker Inhibitory Control and Attention": "FICA",
    "NETHER_KNIGHT": "Nether Knight",
    "DOOR_DECIPHER": "Door Decipher",
    "BARNYARD_BLAST": "Barnyard Blast",
}


def _load_demographic_pids(path: Path, pid_col: str) -> set:
    if not path.exists():
        print(f"[WARN] Demographics file not found: {path}")
        return set()
    df = pd.read_csv(path)
    if pid_col not in df.columns:
        raise KeyError(f"Demographics column not found: {pid_col}")
    return set(df[pid_col].astype(str).str.strip())


def _filter_manager_by_pids(manager: GameDataManager, allowed_pids: set) -> None:
    if not allowed_pids:
        print("[WARN] Demographics PID set empty; skipping filter.")
        return
    before = len(manager.players)
    manager.players = {pid: player for pid, player in manager.players.items() if pid in allowed_pids}
    after = len(manager.players)
    print(f"[INFO] Filtered to demographics PIDs: {before} -> {after}")


def _format_pct(numerator: int, denominator: int) -> str:
    if denominator == 0:
        return "NA"
    val = (numerator / denominator) * 100.0
    if val == 0:
        return "0%"
    return f"{val:.2g}%"

def _get_target_rule_type(game_name: str, game_data, fig_module):
    if game_name != "NETHER_KNIGHT" or not fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
        return None
    sessions_sorted = sorted(game_data.sessions.values(), key=fig_module._session_sort_key)
    for session in sessions_sorted:
        rule_type = fig_module._get_nether_knight_rule_type(session)
        if rule_type is not None:
            return rule_type
    return None

def _session_has_raw_trials(
    session,
    fig_module,
    max_excessive_rt: float,
    rule_type: str | None = None,
) -> bool:
    for trial in session.trials:
        if rule_type is not None and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
            trial_rule = trial.additional_info.get("info", {}).get("rule_type")
            if trial_rule != rule_type:
                continue
        rt_val = fig_module._extract_trial_rt(trial)
        if np.isfinite(rt_val) and rt_val > 0 and rt_val <= max_excessive_rt:
            return True
    return False

def _has_raw_session(
    game_name: str,
    game_data,
    fig_module,
    max_excessive_rt: float,
) -> bool:
    if not game_data or not game_data.sessions:
        return False
    rule_type = _get_target_rule_type(game_name, game_data, fig_module)
    for session in game_data.sessions.values():
        if _session_has_raw_trials(session, fig_module, max_excessive_rt, rule_type=rule_type):
            return True
    return False

def _compute_qc_only_counts(
    fig_module,
    manager: GameDataManager,
    game: str,
    threshold: float,
    max_outlier_pct: float,
    max_excessive_rt: float,
    allowed_pids: set,
    first_session_only: bool,
) -> Dict[str, int]:
    trials_total = 0
    trials_kept = 0
    sessions_included = 0
    sessions_excluded = 0
    participants_total = 0
    participants_excluded = 0
    for pid, player in manager.players.items():
        if pid not in allowed_pids:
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

        pid_trials_total = 0
        pid_trials_kept = 0
        pid_sessions_included = 0
        pid_sessions_excluded = 0
        had_raw_trials = False
        sessions_iter = game_data.sessions.values()
        if first_session_only:
            sessions_iter = sorted(game_data.sessions.values(), key=fig_module._session_sort_key)

        for session in sessions_iter:
            session_rts_raw = []
            for trial in session.trials:
                if target_rule_type is not None:
                    trial_rule = trial.additional_info.get("info", {}).get("rule_type")
                    if trial_rule != target_rule_type:
                        continue
                rt_val = fig_module._extract_trial_rt(trial)
                if np.isfinite(rt_val) and rt_val > 0:
                    session_rts_raw.append(rt_val)

            if not session_rts_raw:
                continue
            had_raw_trials = True

            excessive_outliers = [rt for rt in session_rts_raw if rt > max_excessive_rt]
            excessive_outlier_pct = (len(excessive_outliers) / len(session_rts_raw) * 100.0)
            if excessive_outlier_pct > max_outlier_pct:
                pid_sessions_excluded += 1
                continue

            session_rts_after_excessive = [rt for rt in session_rts_raw if rt <= max_excessive_rt]
            if not session_rts_after_excessive:
                pid_sessions_excluded += 1
                continue

            if threshold is not None and threshold > 0:
                threshold_outliers = [
                    rt for rt in session_rts_after_excessive if rt > threshold
                ]
                threshold_outlier_pct = (len(threshold_outliers) / len(session_rts_after_excessive) * 100.0)
            else:
                threshold_outlier_pct = 0.0

            if threshold_outlier_pct > max_outlier_pct:
                pid_sessions_excluded += 1
                continue

            session_rts_final = [
                rt for rt in session_rts_after_excessive if (threshold is None or rt <= threshold)
            ]
            if not session_rts_final:
                pid_sessions_excluded += 1
                continue

            pid_trials_total = len(session_rts_raw)
            pid_trials_kept += len(session_rts_final)
            pid_sessions_included = 1
            if first_session_only:
                break

        if pid_sessions_included > 0:
            trials_total += pid_trials_total
            trials_kept += pid_trials_kept
            sessions_included += pid_sessions_included
            sessions_excluded += pid_sessions_excluded
            participants_total += 1
        elif had_raw_trials:
            participants_total += 1
            participants_excluded += 1
            sessions_excluded += pid_sessions_excluded

    return {
        "trials_total": trials_total,
        "trials_kept": trials_kept,
        "sessions_included": sessions_included,
        "sessions_excluded": sessions_excluded,
        "participants_excluded": participants_excluded,
        "participants_total": participants_total,
    }


def _build_counts_by_game(
    fig_module,
    manager: GameDataManager,
    games: List[str],
    thresholds: Dict[str, float],
    max_outlier_pct: float,
    max_excessive_rt: float,
    allowed_pids_map: Dict[str, set],
    first_session_only: bool,
) -> Dict[str, Dict[str, int]]:
    counts_by_game = {}
    for game in games:
        threshold = thresholds.get(game)
        counts_by_game[game] = _compute_qc_only_counts(
            fig_module=fig_module,
            manager=manager,
            game=game,
            threshold=threshold,
            max_outlier_pct=max_outlier_pct,
            max_excessive_rt=max_excessive_rt,
            allowed_pids=allowed_pids_map.get(game, set()),
            first_session_only=first_session_only,
        )
    return counts_by_game


def _format_na_row(prefix: str) -> Dict[str, str]:
    return {
        f"{prefix} Trials Total": "NA",
        f"{prefix} Trials Lost": "NA",
        f"{prefix} Trials Lost %": "NA",
        f"{prefix} Sessions Total": "NA",
        f"{prefix} Sessions Lost": "NA",
        f"{prefix} Sessions Lost %": "NA",
        f"{prefix} Participants Total": "NA",
        f"{prefix} Participants Lost": "NA",
    }


def _combine_values(rt_value, grt_value) -> str:
    rt_str = "NA" if rt_value is None else str(rt_value)
    if grt_value is None or grt_value == "NA":
        return rt_str
    return f"{rt_str} ({grt_value})"


def main() -> int:
    warnings.filterwarnings("ignore")

    fig6_path = project_root / "src" / "manuscript-1-figure-scripts" / "Fig6.py"
    spec = __import__("importlib.util").util.spec_from_file_location("Fig6", fig6_path)
    fig6 = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(fig6)
    fig7_path = project_root / "src" / "manuscript-1-figure-scripts" / "Fig7.py"
    spec7 = __import__("importlib.util").util.spec_from_file_location("Fig7", fig7_path)
    fig7 = __import__("importlib.util").util.module_from_spec(spec7)
    spec7.loader.exec_module(fig7)
    fig5_path = project_root / "src" / "manuscript-1-figure-scripts" / "Fig5.py"
    spec5 = __import__("importlib.util").util.spec_from_file_location("Fig5", fig5_path)
    fig5 = __import__("importlib.util").util.module_from_spec(spec5)
    spec5.loader.exec_module(fig5)

    manager = GameDataManager.load_from_pickle(
        project_root / "data" / "structures" / "merged_structure.pkl"
    )
    if FILTER_TO_DEMOGRAPHICS:
        demo_pids = _load_demographic_pids(DEMOGRAPHICS_PATH, DEMOGRAPHICS_PID_COL)
        _filter_manager_by_pids(manager, demo_pids)

    with open(CONFIG_PATH, "r") as f:
        config = json.load(f)

    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)

    rt_games = NIH_TASKS + MC_TASKS
    rt_thresholds = fig6.compute_thresholds_for_games(
        manager=manager,
        games=rt_games,
        max_excessive_rt=max_excessive_rt,
        mad_multiplier=trial_mad_multiplier,
    )
    grt_thresholds = fig7.compute_thresholds_for_games(
        manager=manager,
        games=rt_games,
        max_excessive_rt=max_excessive_rt,
        mad_multiplier=trial_mad_multiplier,
    )

    _pd_games, _consented_ids, _pd_ids, _pair_ids, _test_retest_ids, *_ = fig5.compute_participant_sets(manager)

    mean_mad_multiplier = config.get("mean_mad_multiplier", 3.0)
    df_rt = fig6.build_first_session_rt_wide_table(
        manager=manager,
        games=rt_games,
        thresholds=rt_thresholds,
        max_excessive_rt=max_excessive_rt,
        max_outlier_pct=max_outlier_pct,
    )
    df_acc = fig6.build_accuracy_wide_table(
        combined_df=fig6.build_combined_df_from_manager(manager, filter_game_names=None),
        games=rt_games,
    )
    df_rt = pd.merge(df_rt, df_acc, on="PID", how="inner")
    df_rt = fig6.do_final_value_exclusion(df_rt, mad_multiplier=mean_mad_multiplier)

    df_grt = fig7.build_first_session_rt_wide_table(
        manager=manager,
        games=rt_games,
        thresholds=grt_thresholds,
        max_excessive_rt=max_excessive_rt,
        max_outlier_pct=max_outlier_pct,
    )
    df_grt = pd.merge(df_grt, df_acc, on="PID", how="inner")
    df_grt = fig7.do_final_value_exclusion(df_grt, mad_multiplier=mean_mad_multiplier)

    included_pids_rt = {g: set() for g in rt_games}
    included_pids_grt = {g: set() for g in MC_TASKS}

    eligible_pids_rt = {g: set() for g in rt_games}
    eligible_pids_grt = {g: set() for g in MC_TASKS}
    for pid, player in manager.players.items():
        nih_raw = {}
        for nih_task in NIH_TASKS:
            nih_raw[nih_task] = _has_raw_session(
                nih_task,
                player.get_game(nih_task),
                fig6,
                max_excessive_rt,
            )
        for nih_task, mc_task in zip(NIH_TASKS, MC_TASKS):
            mc_game = player.get_game(mc_task)
            has_mc_rt = _has_raw_session(
                mc_task,
                mc_game,
                fig6,
                max_excessive_rt,
            )
            has_mc_grt = _has_raw_session(
                mc_task,
                mc_game,
                fig7,
                max_excessive_rt,
            )
            if nih_raw[nih_task] and has_mc_rt:
                eligible_pids_rt[nih_task].add(pid)
                eligible_pids_rt[mc_task].add(pid)
            if nih_raw[nih_task] and has_mc_grt:
                eligible_pids_grt[mc_task].add(pid)

    for nih_task, mc_task in zip(NIH_TASKS, MC_TASKS):
        rt_pair = df_rt.dropna(subset=[f"{nih_task}_RT", f"{mc_task}_RT"])
        rt_pids = set(rt_pair["PID"].astype(str))
        included_pids_rt[nih_task] = rt_pids
        included_pids_rt[mc_task] = rt_pids

        grt_pair = df_grt.dropna(subset=[f"{nih_task}_RT", f"{mc_task}_RT"])
        grt_pids = set(grt_pair["PID"].astype(str))
        included_pids_grt[mc_task] = grt_pids

    rt_counts = _build_counts_by_game(
        fig_module=fig6,
        manager=manager,
        games=rt_games,
        thresholds=rt_thresholds,
        max_outlier_pct=max_outlier_pct,
        max_excessive_rt=max_excessive_rt,
        allowed_pids_map=included_pids_rt,
        first_session_only=USE_FIRST_SESSION_ONLY,
    )
    grt_counts = _build_counts_by_game(
        fig_module=fig7,
        manager=manager,
        games=MC_TASKS,
        thresholds=grt_thresholds,
        max_outlier_pct=max_outlier_pct,
        max_excessive_rt=max_excessive_rt,
        allowed_pids_map=included_pids_grt,
        first_session_only=USE_FIRST_SESSION_ONLY,
    )

    def _summarize_counts(counts: Dict[str, int], participants_eligible: int) -> Dict[str, str | int]:
        trials_total = counts["trials_total"]
        trials_kept = counts["trials_kept"]
        trials_excluded = trials_total - trials_kept
        participants_included = counts["participants_total"]
        return {
            "participants_eligible": participants_eligible,
            "participants_included": participants_included,
            "sessions_included": counts["sessions_included"],
            "sessions_excluded": counts["sessions_excluded"],
            "trials_analyzed": trials_kept,
            "trials_excluded": trials_excluded,
            "trials_excluded_pct": _format_pct(trials_excluded, trials_total),
        }

    rows = []
    for game in rt_games:
        rt = rt_counts.get(game)
        rt_summary = _summarize_counts(rt, len(eligible_pids_rt.get(game, set())))
        grt = grt_counts.get(game)
        grt_summary = _summarize_counts(grt, len(eligible_pids_grt.get(game, set()))) if grt is not None else None

        row = {
            "Task": ASSESSMENT_LABELS.get(game, game),
            "Participants Eligible": rt_summary["participants_eligible"],
            "Participants Included": rt_summary["participants_included"],
            "Participants Excluded": rt_summary["participants_eligible"] - rt_summary["participants_included"],
            "Sessions Included": rt_summary["sessions_included"],
            "Sessions Excluded (RT)": rt_summary["sessions_excluded"],
            "Trials Analyzed (RT)": rt_summary["trials_analyzed"],
            "Trials Excluded (RT)": rt_summary["trials_excluded"],
            "Trials Excluded (RT) %": rt_summary["trials_excluded_pct"],
            "Trials Analyzed (gRT)": "NA" if grt_summary is None else grt_summary["trials_analyzed"],
            "Trials Excluded (gRT)": "NA" if grt_summary is None else grt_summary["trials_excluded"],
            "Trials Excluded (gRT) %": "NA" if grt_summary is None else grt_summary["trials_excluded_pct"],
            "Sessions Excluded (gRT)": "NA" if grt_summary is None else grt_summary["sessions_excluded"],
            "Trials Salvaged by gRT": "NA" if grt_summary is None else (rt_summary["trials_excluded"] - grt_summary["trials_excluded"]),
        }
        rows.append(row)

    table = pd.DataFrame(rows)
    for col in table.columns:
        if "gRT" in col:
            table[col] = table[col].where(~table[col].isna(), "NA")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "Table2_Study1_RT_gRT_Trials_Sessions_Loss.csv"
    table.to_csv(csv_path, index=False)
    print(f"[INFO] Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
