#!/usr/bin/env python3
"""
Table3_Study2_RT_gRT_Trials_Sessions_Table.py

Generate a Study 2 (test-retest cohort) table with RT + gRT QC-only trial/session loss.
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
USE_FIRST_SESSION_PAIR_ONLY = True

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


def _count_valid_trials(session, fig_module, max_excessive_rt: float) -> int:
    count = 0
    for t in session.trials:
        rt_val = fig_module._extract_trial_rt(t)
        if np.isfinite(rt_val) and rt_val > 0 and rt_val <= max_excessive_rt:
            count += 1
    return count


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


def _combine_values(rt_value, grt_value) -> str:
    rt_str = "NA" if rt_value is None else str(rt_value)
    if grt_value is None or grt_value == "NA":
        return rt_str
    return f"{rt_str} ({grt_value})"

def _compute_qc_only_counts(
    fig_module,
    manager: GameDataManager,
    game: str,
    threshold: float,
    max_outlier_pct: float,
    max_excessive_rt: float,
    allowed_pids: set,
    min_samples: int,
    first_pair_only: bool,
) -> Dict[str, int]:
    trials_total = 0
    trials_kept = 0
    sessions_total = 0
    sessions_lost = 0
    participants_total = 0
    participants_lost = 0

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
        pid_sessions_total = 0
        pid_sessions_lost = 0
        had_raw_trials = False

        completed_only = [
            s for s in game_data.sessions.values()
            if s.metadata.get("finished", False)
            and _count_valid_trials(s, fig_module, max_excessive_rt) >= min_samples
        ]
        completed_only.sort(key=fig_module._session_sort_key)
        session_pairs = fig_module._select_session_pairs(
            completed_only, game, first_pair_only=first_pair_only
        )

        if not session_pairs:
            all_sess = [
                s for s in game_data.sessions.values()
                if _count_valid_trials(s, fig_module, max_excessive_rt) >= min_samples
            ]
            all_sess.sort(key=fig_module._session_sort_key)
            session_pairs = fig_module._select_session_pairs(
                all_sess, game, first_pair_only=first_pair_only
            )
            if not session_pairs:
                continue

        def _session_counts(session, rule_type=None):
            session_rts_raw = []
            for trial in session.trials:
                if rule_type is not None and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                    trial_rule = trial.additional_info.get("info", {}).get("rule_type")
                    if trial_rule != rule_type:
                        continue
                rt_val = fig_module._extract_trial_rt(trial)
                if np.isfinite(rt_val) and rt_val > 0:
                    session_rts_raw.append(rt_val)
            if not session_rts_raw:
                return None

            excessive_outliers = [rt for rt in session_rts_raw if rt > max_excessive_rt]
            excessive_outlier_pct = (len(excessive_outliers) / len(session_rts_raw) * 100.0)
            if excessive_outlier_pct > max_outlier_pct:
                return None

            session_rts_after_excessive = [rt for rt in session_rts_raw if rt <= max_excessive_rt]
            if not session_rts_after_excessive:
                return None

            if threshold is not None and threshold > 0:
                threshold_outliers = [
                    rt for rt in session_rts_after_excessive if rt > threshold
                ]
                threshold_outlier_pct = (len(threshold_outliers) / len(session_rts_after_excessive) * 100.0)
            else:
                threshold_outlier_pct = 0.0

            if threshold_outlier_pct > max_outlier_pct:
                return None

            session_rts_final = [
                rt for rt in session_rts_after_excessive if (threshold is None or rt <= threshold)
            ]
            if not session_rts_final:
                return None

            return len(session_rts_raw), len(session_rts_final)

        for session_1, session_2, selected_rule_type in session_pairs:
            counts_1 = _session_counts(session_1, rule_type=selected_rule_type)
            counts_2 = _session_counts(session_2, rule_type=selected_rule_type)
            if counts_1 is None or counts_2 is None:
                had_raw_trials = True
                continue
            pid_trials_total = counts_1[0] + counts_2[0]
            pid_trials_kept = counts_1[1] + counts_2[1]
            pid_sessions_total = 2
            pid_sessions_lost = 0
            break

        if pid_sessions_total > 0:
            trials_total += pid_trials_total
            trials_kept += pid_trials_kept
            sessions_total += pid_sessions_total
            sessions_lost += pid_sessions_lost
            if pid_trials_total > 0 and pid_trials_kept == 0:
                participants_lost += 1
            participants_total += 1
        elif had_raw_trials:
            participants_total += 1
            participants_lost += 1

    return {
        "trials_total": trials_total,
        "trials_kept": trials_kept,
        "sessions_total": sessions_total,
        "sessions_lost": sessions_lost,
        "participants_lost": participants_lost,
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
    min_samples: int,
    first_pair_only: bool,
) -> Dict[str, Dict[str, int]]:
    counts_by_game = {}
    for game in games:
        threshold = thresholds.get(game)
        counts = _compute_qc_only_counts(
            fig_module=fig_module,
            manager=manager,
            game=game,
            threshold=threshold,
            max_outlier_pct=max_outlier_pct,
            max_excessive_rt=max_excessive_rt,
            allowed_pids=allowed_pids_map.get(game, set()),
            min_samples=min_samples,
            first_pair_only=first_pair_only,
        )
        trials_total = counts["trials_total"]
        trials_lost = trials_total - counts["trials_kept"]
        counts_by_game[game] = {
            "trials_total": int(trials_total),
            "trials_lost": int(trials_lost),
            "trials_lost_pct": _format_pct(trials_lost, trials_total),
            "sessions_total": int(counts["sessions_total"]),
            "sessions_lost": int(counts["sessions_lost"]),
            "sessions_lost_pct": _format_pct(counts["sessions_lost"], counts["sessions_total"]),
            "participants_total": int(counts["participants_total"]),
            "participants_lost": int(counts["participants_lost"]),
        }
    return counts_by_game


def _collect_pair_stats(
    fig_module,
    manager: GameDataManager,
    game: str,
    threshold: float,
    max_outlier_pct: float,
    max_excessive_rt: float,
    min_samples: int,
    first_pair_only: bool,
) -> Dict[str, object]:
    eligible = 0
    included = 0
    excluded = 0
    raw_counts = []
    kept_counts = []

    def _session_counts(session, rule_type=None):
        session_rts_raw = []
        for trial in session.trials:
            if rule_type is not None and fig_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                trial_rule = trial.additional_info.get("info", {}).get("rule_type")
                if trial_rule != rule_type:
                    continue
            rt_val = fig_module._extract_trial_rt(trial)
            if np.isfinite(rt_val) and rt_val > 0 and rt_val <= max_excessive_rt:
                session_rts_raw.append(rt_val)
        if len(session_rts_raw) < min_samples:
            return None

        if threshold is not None and threshold > 0:
            threshold_outliers = [rt for rt in session_rts_raw if rt > threshold]
            threshold_outlier_pct = (len(threshold_outliers) / len(session_rts_raw) * 100.0)
        else:
            threshold_outlier_pct = 0.0

        if threshold_outlier_pct > max_outlier_pct:
            return None

        session_rts_final = [
            rt for rt in session_rts_raw if (threshold is None or rt <= threshold)
        ]
        if len(session_rts_final) < min_samples:
            return None

        return len(session_rts_raw), len(session_rts_final)

    for pid, player in manager.players.items():
        game_data = player.get_game(game)
        if not game_data or not game_data.sessions:
            continue

        completed_only = [
            s for s in game_data.sessions.values()
            if s.metadata.get("finished", False)
            and _count_valid_trials(s, fig_module, max_excessive_rt) >= min_samples
        ]
        completed_only.sort(key=fig_module._session_sort_key)
        session_pairs = fig_module._select_session_pairs(
            completed_only, game, first_pair_only=first_pair_only
        )

        if not session_pairs:
            all_sess = [
                s for s in game_data.sessions.values()
                if _count_valid_trials(s, fig_module, max_excessive_rt) >= min_samples
            ]
            all_sess.sort(key=fig_module._session_sort_key)
            session_pairs = fig_module._select_session_pairs(
                all_sess, game, first_pair_only=first_pair_only
            )
            if not session_pairs:
                continue

        eligible += 1
        found = False
        for session_1, session_2, selected_rule_type in session_pairs:
            counts_1 = _session_counts(session_1, rule_type=selected_rule_type)
            counts_2 = _session_counts(session_2, rule_type=selected_rule_type)
            if counts_1 is None or counts_2 is None:
                continue

            included += 1
            raw_counts.extend([counts_1[0], counts_2[0]])
            kept_counts.extend([counts_1[1], counts_2[1]])
            found = True
            break

        if not found:
            excluded += 1

    raw_total = int(np.sum(raw_counts)) if raw_counts else 0
    kept_total = int(np.sum(kept_counts)) if kept_counts else 0
    excluded_total = raw_total - kept_total
    excluded_pct = _format_pct(excluded_total, raw_total)

    return {
        "participants_eligible": eligible,
        "participants_included": included,
        "participants_excluded": excluded,
        "paired_sessions": included * 2,
        "trials_total": raw_total,
        "trials_excluded": excluded_total,
        "trials_excluded_pct": excluded_pct,
    }


def main() -> int:
    warnings.filterwarnings("ignore")

    fig9_path = project_root / "src" / "manuscript-1-figure-scripts" / "Fig9.py"
    spec9 = __import__("importlib.util").util.spec_from_file_location("Fig9", fig9_path)
    fig9 = __import__("importlib.util").util.module_from_spec(spec9)
    spec9.loader.exec_module(fig9)
    fig10_path = project_root / "src" / "manuscript-1-figure-scripts" / "Fig10.py"
    spec10 = __import__("importlib.util").util.spec_from_file_location("Fig10", fig10_path)
    fig10 = __import__("importlib.util").util.module_from_spec(spec10)
    spec10.loader.exec_module(fig10)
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
    min_samples = config.get("min_samples", 5)

    rt_thresholds = fig9.compute_thresholds_for_games(
        manager=manager,
        games=MC_TASKS,
        max_excessive_rt=max_excessive_rt,
        mad_multiplier=trial_mad_multiplier,
    )
    grt_thresholds = fig10.compute_thresholds_for_games(
        manager=manager,
        games=MC_TASKS,
        max_excessive_rt=max_excessive_rt,
        mad_multiplier=trial_mad_multiplier,
    )

    rows = []
    for game in MC_TASKS:
        rt = _collect_pair_stats(
            fig_module=fig9,
            manager=manager,
            game=game,
            threshold=rt_thresholds.get(game),
            max_outlier_pct=max_outlier_pct,
            max_excessive_rt=max_excessive_rt,
            min_samples=min_samples,
            first_pair_only=USE_FIRST_SESSION_PAIR_ONLY,
        )
        grt = _collect_pair_stats(
            fig_module=fig10,
            manager=manager,
            game=game,
            threshold=grt_thresholds.get(game),
            max_outlier_pct=max_outlier_pct,
            max_excessive_rt=max_excessive_rt,
            min_samples=min_samples,
            first_pair_only=USE_FIRST_SESSION_PAIR_ONLY,
        )
        rows.append(
            {
                "Task": ASSESSMENT_LABELS.get(game, game),
                "Participants Eligible (RT)": rt["participants_eligible"],
                "Participants Included (RT)": rt["participants_included"],
                "Participants Excluded (RT)": rt["participants_excluded"],
                "Participants Eligible (gRT)": grt["participants_eligible"],
                "Participants Included (gRT)": grt["participants_included"],
                "Participants Excluded (gRT)": grt["participants_excluded"],
                "Paired Sessions (RT)": rt["paired_sessions"],
                "Paired Sessions (gRT)": grt["paired_sessions"],
                "Trials Total (RT)": rt["trials_total"],
                "Trials Analyzed (RT)": rt["trials_total"] - rt["trials_excluded"],
                "Trials Excluded (RT)": rt["trials_excluded"],
                "Trials Excluded (RT) %": rt["trials_excluded_pct"],
                "Trials Total (gRT)": grt["trials_total"],
                "Trials Analyzed (gRT)": grt["trials_total"] - grt["trials_excluded"],
                "Trials Excluded (gRT)": grt["trials_excluded"],
                "Trials Excluded (gRT) %": grt["trials_excluded_pct"],
                "Trials Salvaged by gRT": rt["trials_excluded"] - grt["trials_excluded"],
            }
        )

    table = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "Table3_Study2_RT_gRT_Trials_Sessions_Loss.csv"
    table.to_csv(csv_path, index=False)
    print(f"[INFO] Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
