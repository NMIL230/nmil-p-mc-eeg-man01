#!/usr/bin/env python3

import sys
from pathlib import Path
import warnings
import json
import math
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Dict, List, Any

# NEW: For ICC and potential BF
import pingouin as pg

# -----------------------------------------------------------------------------
# Add project root to path
# -----------------------------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

# If you have a data structure manager
from src.data_structures.game_data import GameDataManager, BarnyardBlastTrial, NetherKnightTrial, DoorDecipherTrial, ParrotSanctuaryTrial

##############################################################################
# PLOTTING PARAMETERS (matching sample script aesthetics)
##############################################################################
FIG_SIZE = 5.0
SUPER_TITLE_FONT_SIZE = 22
SUPER_TITLE = "Test-Retest Reliability of pixelDOPA Gaze Response Times"
SUPTITLE_Y = .95

MARKER_SIZE = 150.0
MARKER_ALPHA = 0.5
MARKER_COLOR = "steelblue"

REG_LINE_WIDTH = 3.5
REG_COLOR = "darkorange"

AXIS_LABEL_FONT_SIZE = 18
TICK_LABEL_FONT_SIZE = 16
TICK_LENGTH = 6
TICK_WIDTH = 1
BOTTOM_XLABEL_Y = 0.025
LEFT_YLABEL_X   = 0.045

N_MAJOR_TICKS = 5

SPINE_LINEWIDTH = 1

USE_RESPONSE_TIMES = False
REQUIRE_MATCHING_NK_RULE_TYPE = True
INCLUDE_WITHIN_HALF_DAY = True
INCLUDE_WITHIN_ONE_DAY = True
INCLUDE_BEYOND_ONE_DAY = True
HALF_DAY_HOURS = 12.0
ONE_DAY_HOURS = 24.0
FILTER_TO_DEMOGRAPHICS = True
# When True, use the first valid session pair per game (no time-gap constraint).
USE_FIRST_SESSION_PAIR_ONLY = True
DEMOGRAPHICS_PATH = project_root / "data" / "demographics" / "MCEEG Demographics - 1-14-26.csv"
DEMOGRAPHICS_PID_COL = "MC-EEG"

def _format_sigfig(val: float, sig: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    val = float(val)
    if val == 0:
        return "0"
    return f"{val:.{sig}g}"


def _format_pval(val: float) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    val = float(val)
    if val < 0.001:
        return f"{val:.1e}"
    return f"{val:.2g}"

##############################################################################
# HELPER: Convert underscores to Camel Case
##############################################################################
def convert_to_camel_case(game_name: str) -> str:
    if not game_name:
        return game_name
    parts = game_name.split("_")
    return " ".join(word.capitalize() for word in parts)

##############################################################################
# EXISTING HELPER FUNCTIONS
##############################################################################
def _extract_trial_rt(trial, use_reaction_time: bool = USE_RESPONSE_TIMES) -> float:
    if not use_reaction_time:
        if isinstance(trial, BarnyardBlastTrial):
            tval = trial.additional_info.get("time_to_target_chosen")
            return tval if tval is not None else float("nan")
        elif isinstance(trial, NetherKnightTrial):
            sval = trial.additional_info.get("time_to_skeleton_chosen")
            return sval if sval is not None else float("nan")
        elif isinstance(trial, DoorDecipherTrial):
            dval = trial.additional_info.get("time_to_door_fixation")
            return dval if dval is not None else float("nan")
        elif isinstance(trial, ParrotSanctuaryTrial):
            dval = trial.additional_info.get("time_to_target")
            return dval if dval is not None else float("nan")
        else:
            return trial.reaction_time
    else:
        return trial.reaction_time

def load_config(config_path: Path) -> Dict[str, float]:
    with open(config_path, 'r') as f:
        config = json.load(f)
    return config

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


def _load_demographics_df(path: Path, pid_col: str) -> pd.DataFrame:
    if not path.exists():
        print(f"[WARN] Demographics file not found: {path}")
        return pd.DataFrame(columns=[pid_col, "age", "sex"])
    df = pd.read_csv(path)
    if pid_col not in df.columns:
        raise KeyError(f"Demographics column not found: {pid_col}")
    df[pid_col] = df[pid_col].astype(str).str.strip()
    return df


def _summarize_panel_demographics(
    demo_df: pd.DataFrame, pid_col: str, pids: set
) -> Dict[str, float]:
    if demo_df.empty or not pids:
        return {
            "n": 0,
            "age_min": float("nan"),
            "age_max": float("nan"),
            "female": 0,
            "male": 0,
            "unknown": 0,
        }
    sub = demo_df[demo_df[pid_col].isin(pids)].copy()
    n = len(sub)
    ages = pd.to_numeric(sub.get("age"), errors="coerce").dropna()
    age_min = float(ages.min()) if len(ages) else float("nan")
    age_max = float(ages.max()) if len(ages) else float("nan")
    sex = sub.get("sex").astype(str).str.strip().str.upper()
    female = int((sex == "F").sum())
    male = int((sex == "M").sum())
    unknown = int(n - female - male)
    return {
        "n": n,
        "age_min": age_min,
        "age_max": age_max,
        "female": female,
        "male": male,
        "unknown": unknown,
    }


def _write_panel_demographics(
    panel_demographics: Dict[str, Dict[str, float]],
    output_dir: Path,
    prefix: str = "panel_demographics",
) -> None:
    if not panel_demographics:
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / f"{prefix}.json"
    with open(json_path, "w") as f:
        json.dump(panel_demographics, f, indent=2)
    rows = []
    for panel, stats in panel_demographics.items():
        row = {"panel": panel}
        row.update(stats)
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / f"{prefix}.csv", index=False)
    print(f"[INFO] Panel demographics saved to {json_path}")

def compute_log_mad_threshold(rts: np.ndarray, multiplier: float = 3.0) -> float:
    rts = rts[np.isfinite(rts) & (rts > 0)]
    if len(rts) == 0:
        return None
    log_rts = np.log(rts)
    median_log = np.median(log_rts)
    mad_log = np.median(np.abs(log_rts - median_log))
    threshold_log = median_log + multiplier * mad_log
    threshold = np.exp(threshold_log)
    return threshold

def compute_thresholds_for_games(manager: GameDataManager, games: List[str], max_excessive_rt: float, mad_multiplier: float) -> Dict[str, float]:
    game_rt_data = {g: [] for g in games}
    for player in manager.players.values():
        for game_name, game in player.games.items():
            if game_name in game_rt_data:
                for session in game.sessions.values():
                    for trial in session.trials:
                        rt_val = _extract_trial_rt(trial)
                        if (np.isfinite(rt_val) and rt_val > 0 and rt_val <= max_excessive_rt):
                            game_rt_data[game_name].append(rt_val)
    game_thresholds = {}
    for game_name, rts in game_rt_data.items():
        rts_array = np.array(rts, dtype=float)
        thresh = compute_log_mad_threshold(rts_array, multiplier=mad_multiplier)
        game_thresholds[game_name] = thresh
    return game_thresholds

##############################################################################
# NEW HELPER: Count valid trials in a session based on the raw criteria.
##############################################################################
def count_valid_trials(session, config):
    count = 0
    for t in session.trials:
        rt_val = _extract_trial_rt(t)
        if np.isfinite(rt_val) and rt_val > 0 and rt_val <= config['max_excessive_rt']:
            count += 1
    return count

def _session_sort_key(session):
    ts = getattr(session, "timestamp", None)
    if ts is None:
        return (1, None)
    try:
        return (0, pd.to_datetime(ts))
    except Exception:
        return (0, str(ts))

def _session_datetime(session):
    ts = getattr(session, "timestamp", None)
    if ts is None:
        return None
    try:
        return pd.to_datetime(ts)
    except Exception:
        return None

def _session_delta_hours(session_1, session_2):
    dt1 = _session_datetime(session_1)
    dt2 = _session_datetime(session_2)
    if dt1 is None or dt2 is None:
        return None
    delta_seconds = abs((dt2 - dt1).total_seconds())
    return delta_seconds / 3600.0

def _include_pair_by_time(session_1, session_2):
    if INCLUDE_WITHIN_HALF_DAY and INCLUDE_WITHIN_ONE_DAY and INCLUDE_BEYOND_ONE_DAY:
        return True
    delta_hours = _session_delta_hours(session_1, session_2)
    if delta_hours is None:
        return False
    if delta_hours <= HALF_DAY_HOURS:
        return INCLUDE_WITHIN_HALF_DAY
    if delta_hours <= ONE_DAY_HOURS:
        return INCLUDE_WITHIN_ONE_DAY
    return INCLUDE_BEYOND_ONE_DAY

def _get_nether_knight_rule_type(session):
    rule_types = {
        t.additional_info.get("info", {}).get("rule_type")
        for t in session.trials
    }
    rule_types = {rt for rt in rule_types if rt is not None}
    if len(rule_types) == 1:
        return next(iter(rule_types))
    return None

def _select_session_pairs(
    sessions,
    game_name,
    require_matching_nk_rule_type=REQUIRE_MATCHING_NK_RULE_TYPE,
    first_pair_only: bool = False,
):
    if len(sessions) < 2:
        return []
    if first_pair_only:
        sessions_sorted = sorted(sessions, key=_session_sort_key)
        if game_name == "NETHER_KNIGHT" and require_matching_nk_rule_type:
            sessions_by_rule = {}
            for session in sessions_sorted:
                rule_type = _get_nether_knight_rule_type(session)
                if rule_type is None:
                    continue
                sessions_by_rule.setdefault(rule_type, []).append(session)
                if len(sessions_by_rule[rule_type]) >= 2:
                    return [(sessions_by_rule[rule_type][0], sessions_by_rule[rule_type][1], rule_type)]
            return []
        return [(sessions_sorted[0], sessions_sorted[1], None)]
    if game_name != "NETHER_KNIGHT" or not require_matching_nk_rule_type:
        for i in range(len(sessions) - 1):
            for j in range(i + 1, len(sessions)):
                if _include_pair_by_time(sessions[i], sessions[j]):
                    return [(sessions[i], sessions[j], None)]
        return []

    sessions_by_rule = {}
    rule_order = []
    for session in sessions:
        rule_type = _get_nether_knight_rule_type(session)
        if rule_type is None:
            continue
        if rule_type not in sessions_by_rule:
            sessions_by_rule[rule_type] = []
            rule_order.append(rule_type)
        sessions_by_rule[rule_type].append(session)

    pairs = []
    for rule_type in rule_order:
        rule_sessions = sessions_by_rule[rule_type]
        if len(rule_sessions) >= 2:
            found_pair = None
            for i in range(len(rule_sessions) - 1):
                for j in range(i + 1, len(rule_sessions)):
                    if _include_pair_by_time(rule_sessions[i], rule_sessions[j]):
                        found_pair = (rule_sessions[i], rule_sessions[j], rule_type)
                        break
                if found_pair is not None:
                    break
            if found_pair is not None:
                pairs.append(found_pair)
    return pairs

##############################################################################
# UPDATED FUNCTION: filter_player_game_sessions
#   Now excludes sessions that have fewer than min_samples valid trials,
#   not just after outlier filtering.
##############################################################################
def filter_player_game_sessions(
    manager: GameDataManager,
    pid: str,
    game_name: str,
    threshold: float,
    max_outlier_pct: float,
    max_excessive_rt: float,
    min_samples: int
) -> List[float]:
    player = manager.get_player(pid)
    if not player:
        return None
    game = player.get_game(game_name)
    if not game or not game.sessions:
        return None

    all_filtered_trials = []
    session_exclusions = []

    for session_id, session in game.sessions.items():
        session_rts_raw = []
        for t in session.trials:
            rt_val = _extract_trial_rt(t)
            if np.isfinite(rt_val) and rt_val > 0:
                session_rts_raw.append(rt_val)

        # Drop session if raw valid trials are fewer than min_samples
        if len(session_rts_raw) < min_samples:
            session_exclusions.append((session_id, f"Fewer than min_samples ({min_samples}) in raw session"))
            continue

        excessive_outliers = [rt for rt in session_rts_raw if rt > max_excessive_rt]
        excessive_outlier_pct = (len(excessive_outliers) / len(session_rts_raw)) * 100

        if excessive_outlier_pct > max_outlier_pct:
            session_exclusions.append((session_id, f"Excluded: excessive outlier pct = {excessive_outlier_pct:.2f}% (> {max_outlier_pct}%)"))
            continue
        else:
            session_rts_after_excessive = [rt for rt in session_rts_raw if rt <= max_excessive_rt]

        if len(session_rts_after_excessive) == 0:
            session_exclusions.append((session_id, "All trials excessive after Step 1"))
            continue

        if threshold is not None and threshold > 0:
            threshold_outliers = [rt for rt in session_rts_after_excessive if rt > threshold]
            threshold_outlier_pct = (len(threshold_outliers) / len(session_rts_after_excessive)) * 100
        else:
            threshold_outlier_pct = 0

        if threshold_outlier_pct > max_outlier_pct:
            session_exclusions.append((session_id, f"Excluded: threshold outlier pct = {threshold_outlier_pct:.2f}% (> {max_outlier_pct}%)"))
            continue
        else:
            session_rts_final = [rt for rt in session_rts_after_excessive if rt <= threshold]
            if len(session_rts_final) == 0:
                session_exclusions.append((session_id, "All trials exceeded threshold in Step 2"))
                continue

            if len(session_rts_final) < min_samples:
                session_exclusions.append((session_id, f"Fewer than min_samples ({min_samples}) remain after filtering"))
                continue

            all_filtered_trials.extend(session_rts_final)

    if len(session_exclusions) > 0:
        print(f"DEBUG: For PID {pid}, Game {game_name}, the following sessions were excluded or dropped:")
        for sid, reason in session_exclusions:
            print(f"   Session ID {sid} excluded: {reason}")

    if len(all_filtered_trials) == 0:
        return None
    return all_filtered_trials

##############################################################################
# UPDATED FUNCTION: create_test_retest_figure_with_outlier_exclusion
#   Now only selects sessions that meet the min_samples requirement.
##############################################################################
def create_test_retest_figure_with_outlier_exclusion(manager: GameDataManager, output_dir: Path, config: Dict[str, Any]) -> None:
    games_of_interest = ['NETHER_KNIGHT', 'DOOR_DECIPHER', 'BARNYARD_BLAST']
    use_incomplete_sessions = True

    # Compute thresholds
    game_thresholds = compute_thresholds_for_games(
        manager,
        games_of_interest,
        max_excessive_rt=config['max_excessive_rt'],
        mad_multiplier=config['trial_mad_multiplier']
    )
    
    def filter_session_trials(session, threshold, pid, game, manager, config, rule_type=None):
        session_rts = []
        for t in session.trials:
            if rule_type is not None and REQUIRE_MATCHING_NK_RULE_TYPE:
                trial_rule = t.additional_info.get("info", {}).get("rule_type")
                if trial_rule != rule_type:
                    continue
            rt_val = _extract_trial_rt(t)
            if np.isfinite(rt_val) and rt_val > 0 and rt_val <= config['max_excessive_rt']:
                session_rts.append(rt_val)
        if len(session_rts) < config['min_samples']:
            return None
        outliers = [rt for rt in session_rts if rt > threshold]
        outlier_pct = (len(outliers) / len(session_rts)) * 100 if session_rts else 0
        if outlier_pct > config['max_outlier_pct']:
            return None
        session_rts_final = [rt for rt in session_rts if rt <= threshold]
        if len(session_rts_final) < config['min_samples']:
            return None
        return session_rts_final

    # Only select sessions that meet min_samples.
    # We use our new count_valid_trials() helper to filter sessions early.
    test_retest_data = {game: [] for game in games_of_interest}
    selected_pids = {game: set() for game in games_of_interest}
    
    for pid, player in manager.players.items():
        for game in games_of_interest:
            if pid in selected_pids[game]:
                continue
            game_data = player.get_game(game)
            if game_data is None:
                continue

            if not use_incomplete_sessions:
                possible_sessions = [
                    s for s in game_data.sessions.values() 
                    if s.metadata.get('finished', False) and count_valid_trials(s, config) >= config['min_samples']
                ]
                possible_sessions.sort(key=_session_sort_key)
                session_pairs = _select_session_pairs(
                    possible_sessions, game, first_pair_only=USE_FIRST_SESSION_PAIR_ONLY
                )
                if not session_pairs:
                    continue
            else:
                completed_only = [
                    s for s in game_data.sessions.values() 
                    if s.metadata.get('finished', False) and count_valid_trials(s, config) >= config['min_samples']
                ]
                completed_only.sort(key=_session_sort_key)
                
                session_pairs = _select_session_pairs(
                    completed_only, game, first_pair_only=USE_FIRST_SESSION_PAIR_ONLY
                )
                if not session_pairs:
                    all_sess = [s for s in game_data.sessions.values() if count_valid_trials(s, config) >= config['min_samples']]
                    all_sess.sort(key=_session_sort_key)
                    session_pairs = _select_session_pairs(
                        all_sess, game, first_pair_only=USE_FIRST_SESSION_PAIR_ONLY
                    )
                    if not session_pairs:
                        continue
                    
            threshold = game_thresholds.get(game, None)
            if threshold is None:
                continue
            
            for session_1, session_2, selected_rule_type in session_pairs:
                session_1_filtered = filter_session_trials(session_1, threshold, pid, game, manager, config, rule_type=selected_rule_type)
                session_2_filtered = filter_session_trials(session_2, threshold, pid, game, manager, config, rule_type=selected_rule_type)

                if session_1_filtered is None or session_2_filtered is None:
                    continue

                rt1 = np.mean(session_1_filtered) if session_1_filtered else np.nan
                rt2 = np.mean(session_2_filtered) if session_2_filtered else np.nan

                if not np.isnan(rt1) and not np.isnan(rt2):
                    pair_id = pid if selected_rule_type is None else f"{pid}:{selected_rule_type}"
                    test_retest_data[game].append({
                        "PairID": pair_id,
                        "PID": pid,
                        "Session1_RT": rt1,
                        "Session2_RT": rt2,
                        "RuleType": selected_rule_type,
                    })
                    selected_pids[game].add(pid)
                    break

    # Panel-level demographics (one per game panel)
    demo_df = _load_demographics_df(DEMOGRAPHICS_PATH, DEMOGRAPHICS_PID_COL)
    panel_demographics = {}
    for game in games_of_interest:
        pids = {row["PID"] for row in test_retest_data.get(game, [])}
        panel_demographics[game] = _summarize_panel_demographics(
            demo_df,
            DEMOGRAPHICS_PID_COL,
            pids,
        )
    _write_panel_demographics(panel_demographics, output_dir)
    figure_pids = set()
    for game in games_of_interest:
        figure_pids.update({row["PID"] for row in test_retest_data.get(game, [])})
    figure_demographics = {
        "Fig10": _summarize_panel_demographics(
            demo_df, DEMOGRAPHICS_PID_COL, figure_pids
        )
    }
    _write_panel_demographics(
        figure_demographics, output_dir, prefix="figure_demographics"
    )
    
    # Create the figure
    fig, axes = plt.subplots(1, 3, figsize=(FIG_SIZE * 3, FIG_SIZE))
    fig.suptitle(SUPER_TITLE, fontsize=SUPER_TITLE_FONT_SIZE, y=SUPTITLE_Y)

    for ax, game in zip(axes, games_of_interest):
        data = test_retest_data[game]
        if len(data) == 0:
            ax.text(
                0.5, 0.5,
                f"No test-retest data\nfor {convert_to_camel_case(game)}",
                ha='center', va='center', fontsize=12
            )
            ax.set_title(convert_to_camel_case(game), fontsize=AXIS_LABEL_FONT_SIZE)
            ax.grid(False)
            for spine in ["top", "right", "bottom", "left"]:
                ax.spines[spine].set_visible(True)
                ax.spines[spine].set_linewidth(SPINE_LINEWIDTH)
                ax.spines[spine].set_color("black")
            ax.tick_params(
                axis="both",
                which="major",
                direction="out",
                length=TICK_LENGTH,
                width=TICK_WIDTH,
                colors="black",
                labelsize=TICK_LABEL_FONT_SIZE
            )
            ax.set_aspect('equal', adjustable='box')
            continue
        
        df = pd.DataFrame(data)
        ax.scatter(df['Session1_RT'], df['Session2_RT'], s=MARKER_SIZE, alpha=MARKER_ALPHA, color=MARKER_COLOR)
        combined_vals = np.concatenate([df["Session1_RT"].values, df["Session2_RT"].values])
        val_min = np.min(combined_vals)
        val_max = np.max(combined_vals)
        if np.isclose(val_min, val_max):
            val_min -= 1e-6
            val_max += 1e-6
        # Compute a 5% buffer on the data range
        range_val = val_max - val_min
        buffer = 0.05 * range_val
        axis_min = round(val_min - buffer, 1)
        axis_max = round(val_max + buffer, 1)

        # Plot the dotted line of equality using the buffered limits
        ax.plot([axis_min, axis_max], [axis_min, axis_max], linestyle=':', color='grey')

        sns.regplot(
            x="Session1_RT",
            y="Session2_RT",
            data=df,
            scatter=False,
            color=REG_COLOR,
            line_kws={'linewidth': REG_LINE_WIDTH},
            ci=None,
            ax=ax,
            truncate=False
        )
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.grid(False)
        for spine in ["top", "right", "bottom", "left"]:
            ax.spines[spine].set_visible(True)
            ax.spines[spine].set_linewidth(SPINE_LINEWIDTH)
            ax.spines[spine].set_color("black")
        ax.tick_params(
            axis="both",
            which="major",
            direction="out",
            length=TICK_LENGTH,
            width=TICK_WIDTH,
            colors="black",
            labelsize=TICK_LABEL_FONT_SIZE
        )
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlim(axis_min, axis_max)
        ax.set_ylim(axis_min, axis_max)

        # Generate ticks and round them to one decimal place
        xticks = np.round(np.linspace(axis_min, axis_max, N_MAJOR_TICKS), 1)
        yticks = np.round(np.linspace(axis_min, axis_max, N_MAJOR_TICKS), 1)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ax.set_title(convert_to_camel_case(game), fontsize=AXIS_LABEL_FONT_SIZE)
        df_long = []
        for _, row in df.iterrows():
            df_long.append({'PairID': row['PairID'], 'Session': 1, 'RT': row['Session1_RT']})
            df_long.append({'PairID': row['PairID'], 'Session': 2, 'RT': row['Session2_RT']})
        df_long = pd.DataFrame(df_long)
        icc_result = pg.intraclass_corr(
            data=df_long,
            targets='PairID',
            raters='Session',
            ratings='RT'
        )
        icc_row = icc_result.query("Type == 'ICC2'")
        if len(icc_row) == 0:
            icc_val = np.nan
            p_val = np.nan
        else:
            icc_val = icc_row['ICC'].values[0]
            p_val = icc_row['pval'].values[0]
        n = len(df)
        ax.text(
            0.03, 0.95,
            f"ICC = {_format_sigfig(icc_val, 2)}\np = {_format_pval(p_val)}\nn = {n}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=AXIS_LABEL_FONT_SIZE - 2,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="none")
        )
    
    fig.subplots_adjust(left=0.08, bottom=0.130, right=0.97, top=0.82, wspace=0.20)
    fig.text(0.5, BOTTOM_XLABEL_Y, "Session 1 Mean gRT (s)", ha='center', va='center', fontsize=AXIS_LABEL_FONT_SIZE)
    fig.text(LEFT_YLABEL_X, 0.5, "Session 2 Mean gRT (s)", ha='center', va='center', rotation='vertical', fontsize=AXIS_LABEL_FONT_SIZE)

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / 'Fig10.png'
    plt.savefig(png_path, dpi=400, bbox_inches='tight')
    pdf_path = output_dir / 'Fig10.pdf'
    plt.savefig(pdf_path, dpi=400, bbox_inches='tight')
    plt.close()
    print(f"Test-retest figure saved to {png_path}")
    print(f"Test-retest figure also saved as PDF to {pdf_path}")

##############################################################################
# main()
##############################################################################
def main():
    warnings.filterwarnings('ignore')
    data_dir = project_root / 'data'
    structures_dir = data_dir / 'structures'
    config_path = project_root / 'cleaning_config.json'
    config = load_config(config_path)
    manager = GameDataManager.load_from_pickle(structures_dir / 'merged_structure.pkl')
    if FILTER_TO_DEMOGRAPHICS:
        demo_pids = _load_demographic_pids(DEMOGRAPHICS_PATH, DEMOGRAPHICS_PID_COL)
        _filter_manager_by_pids(manager, demo_pids)
    test_retest_dir = project_root / 'manuscript-1-figures' / 'Fig10'
    create_test_retest_figure_with_outlier_exclusion(manager, test_retest_dir, config)
    print("Done creating test-retest figure with outlier exclusion.")

if __name__ == '__main__':
    sys.exit(main())
