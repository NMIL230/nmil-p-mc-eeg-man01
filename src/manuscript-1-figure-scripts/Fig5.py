#!/usr/bin/env python3
"""
Fig5.py

Generate participant flow counts and a simple flowchart for Figure 5.
"""

import contextlib
import importlib.util
import io
import json
import sys
import warnings
from pathlib import Path
from typing import Dict, Iterable, Set, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

# -----------------------------------------------------------------------------
# Add project root to path
# -----------------------------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.data_structures.game_data import GameDataManager

##############################################################################
# DATA DEFINITIONS (edit if needed)
##############################################################################
# NIH Toolbox tasks present in merged_structure.pkl
NIH_TASKS = {
    "Pattern Comparison Processing Speed",
    "Dimensional Change Card Sort",
    "Flanker Inhibitory Control and Attention",
    "List Sorting Working Memory",
    "Picture Sequence Memory Form A",
    "Picture Vocabulary",
    "Oral Reading Recognition",
}

# Used task pairs (PD minigame -> NIH task)
USED_TASK_PAIR_MAP = {
    "NETHER_KNIGHT": "Flanker Inhibitory Control and Attention",
    "DOOR_DECIPHER": "Dimensional Change Card Sort",
    "BARNYARD_BLAST": "Pattern Comparison Processing Speed",
    "BUILD_MASTER": "List Sorting Working Memory",
}

# Test-retest games used in reliability analyses
TEST_RETEST_GAMES = [
    "NETHER_KNIGHT",
    "DOOR_DECIPHER",
    "BARNYARD_BLAST",
]

# Other-study definitions
BM_SS_PAIR_GAMES = {"BUILD_MASTER", "SLIME_SQUASH"}
ICERACER_GAMES = {"ICERACER"}
REQUIRE_BM_SS_PAIR = True

# Minimum sessions for a test-retest contribution
TEST_RETEST_MIN_SESSIONS = 2

# If True, "used task pair" requires BOTH PD and NIH tasks in a pair.
# If False, counts anyone with at least one PD task from USED_TASK_PAIR_MAP.
REQUIRE_NIH_FOR_PAIR = True

# If None, PD minigames are inferred as (all games minus NIH tasks).
# Otherwise, set to a custom iterable of PD minigame names.
PD_MINIGAMES_OVERRIDE = None

# Exclude non-task games from PD minigame counts (edit as needed).
PD_MINIGAME_EXCLUDE = {"TUTORIAL", "FREE_PLAY"}

# Demographics filtering
FILTER_TO_DEMOGRAPHICS = True
DEMOGRAPHICS_PATH = project_root / "data" / "demographics" / "MCEEG Demographics - 1-14-26.csv"
DEMOGRAPHICS_PID_COL = "MC-EEG"
CONFIG_PATH = project_root / "cleaning_config.json"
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
PAIR_LABELS = [
    ("Pattern Comparison Processing Speed", "NETHER_KNIGHT"),
    ("Dimensional Change Card Sort", "DOOR_DECIPHER"),
    ("Flanker Inhibitory Control and Attention", "BARNYARD_BLAST"),
]
BM_LSWM_BUILD_MODES = ["D2_3COLOR"]
LSWM_FORMS = [1, 2]

##############################################################################
# PLOTTING PARAMETERS
##############################################################################
FIG_WIDTH = 10.5
FIG_HEIGHT = 7.2
FONT_SIZE = 12
BOX_PAD = 0.0
BOX_LINEWIDTH = 1.5
ARROW_LINEWIDTH = 1.5
BOX_FACE_COLOR = "white"
BOX_EDGE_COLOR = "black"
ARROW_COLOR = "black"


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


@contextlib.contextmanager
def _suppress_output():
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        yield


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compute_parity_rt_pids(manager, fig6_module, config: Dict[str, float]) -> Set[str]:
    trial_mad_multiplier = config.get("trial_mad_multiplier", 4.0)
    mean_mad_multiplier = config.get("mean_mad_multiplier", 3.0)
    max_excessive_rt = config.get("max_excessive_rt", 10.0)
    max_outlier_pct = config.get("max_outlier_pct", 33.0)
    remove_final_outlier_participants = config.get("remove_final_outlier_participants", True)

    combined_df = fig6_module.build_combined_df_from_manager(manager, filter_game_names=None)
    all_games = NIH_RT_TASKS + MC_RT_TASKS
    with _suppress_output():
        df_allgames_rt, _summary_df = fig6_module.filter_rt_all_games_once(
            manager=manager,
            combined_df=combined_df,
            games=all_games,
            mad_multiplier=trial_mad_multiplier,
            max_excessive_rt=max_excessive_rt,
            max_outlier_pct=max_outlier_pct,
        )
    df_allgames_acc = fig6_module.build_accuracy_wide_table(combined_df=combined_df, games=all_games)
    df_wide_all = pd.merge(df_allgames_rt, df_allgames_acc, on="PID", how="inner")
    if remove_final_outlier_participants:
        df_wide_all = fig6_module.do_final_value_exclusion(df_wide_all, mad_multiplier=mean_mad_multiplier)

    pair_mask = False
    for nih_task, mc_task in PAIR_LABELS:
        pair_mask = pair_mask | (
            df_wide_all[f"{nih_task}_RT"].notna() & df_wide_all[f"{mc_task}_RT"].notna()
        )
    return set(df_wide_all[pair_mask]["PID"])


def _compute_bm_lswm_pids(manager, fig10_module) -> Set[str]:
    session_map = fig10_module.build_session_mapping(manager)
    pids: Set[str] = set()
    for pid, player_data in manager.players.items():
        for bm_mode in BM_LSWM_BUILD_MODES:
            bm_fit = fig10_module.get_first_bm_fit(player_data, bm_mode, session_map)
            if not bm_fit:
                continue
            for form in LSWM_FORMS:
                lswm_fits = fig10_module.get_lswm_fits_by_session(player_data, form)
                if lswm_fits:
                    pids.add(pid)
                    break
            if pid in pids:
                break
    return pids


def _compute_parity_pids(manager, fig6_module, config: Dict[str, float], fig10_module=None) -> Set[str]:
    parity_pids = _compute_parity_rt_pids(manager, fig6_module, config)
    if fig10_module is not None:
        parity_pids |= _compute_bm_lswm_pids(manager, fig10_module)
    return parity_pids


def _compute_reliability_pids(manager, fig8_module, config: Dict[str, float]) -> Set[str]:
    games = ["NETHER_KNIGHT", "DOOR_DECIPHER", "BARNYARD_BLAST"]
    with _suppress_output():
        game_thresholds = fig8_module.compute_thresholds_for_games(
            manager,
            games,
            max_excessive_rt=config["max_excessive_rt"],
            mad_multiplier=config["trial_mad_multiplier"],
        )

    def _filter_session_trials(session, threshold, rule_type=None):
        session_rts = []
        for t in session.trials:
            if rule_type is not None and fig8_module.REQUIRE_MATCHING_NK_RULE_TYPE:
                trial_rule = t.additional_info.get("info", {}).get("rule_type")
                if trial_rule != rule_type:
                    continue
            rt_val = fig8_module._extract_trial_rt(t)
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

    reliability_pids: Set[str] = set()
    for pid, player in manager.players.items():
        for game in games:
            game_data = player.get_game(game)
            if game_data is None:
                continue

            completed_only = [
                s for s in game_data.sessions.values()
                if s.metadata.get("finished", False)
                and fig8_module.count_valid_trials(s, config) >= config["min_samples"]
            ]
            completed_only.sort(key=fig8_module._session_sort_key)
            session_pairs = fig8_module._select_session_pairs(completed_only, game)

            if not session_pairs:
                all_sess = [
                    s for s in game_data.sessions.values()
                    if fig8_module.count_valid_trials(s, config) >= config["min_samples"]
                ]
                all_sess.sort(key=fig8_module._session_sort_key)
                session_pairs = fig8_module._select_session_pairs(all_sess, game)
                if not session_pairs:
                    continue

            threshold = game_thresholds.get(game)
            if threshold is None:
                continue

            for session_1, session_2, selected_rule_type in session_pairs:
                s1 = _filter_session_trials(session_1, threshold, rule_type=selected_rule_type)
                s2 = _filter_session_trials(session_2, threshold, rule_type=selected_rule_type)
                if s1 is None or s2 is None:
                    continue
                reliability_pids.add(pid)
                break
    return reliability_pids


def _collect_all_games(manager: GameDataManager) -> Set[str]:
    all_games: Set[str] = set()
    for player in manager.players.values():
        all_games.update(player.games.keys())
    return all_games


def _resolve_pd_minigames(all_games: Set[str]) -> Set[str]:
    if PD_MINIGAMES_OVERRIDE is not None:
        pd_games = set(PD_MINIGAMES_OVERRIDE)
    else:
        pd_games = {g for g in all_games if g not in NIH_TASKS}
    return pd_games - set(PD_MINIGAME_EXCLUDE)


def _has_test_retest(player, games: Iterable[str], min_sessions: int) -> bool:
    for game in games:
        game_data = player.games.get(game)
        if game_data is None:
            continue
        if len(game_data.sessions) >= min_sessions:
            return True
    return False


def compute_participant_sets(
    manager: GameDataManager,
) -> Tuple[
    Set[str],
    Set[str],
    Set[str],
    Set[str],
    Set[str],
    Set[str],
    Set[str],
    Set[str],
]:
    """
    Returns:
        pd_games, consented_ids, pd_ids, pair_ids, test_retest_ids,
        iceracer_ids, bm_ss_pair_ids, other_study_ids
    """
    all_games = _collect_all_games(manager)
    pd_games = _resolve_pd_minigames(all_games)

    consented_ids: Set[str] = set()
    pd_ids: Set[str] = set()
    pair_ids: Set[str] = set()
    test_retest_ids: Set[str] = set()
    iceracer_ids: Set[str] = set()
    bm_ss_pair_ids: Set[str] = set()

    for pid, player in manager.players.items():
        if not player.games:
            continue
        player_games = set(player.games.keys())
        consented_ids.add(pid)

        if player_games & pd_games:
            pd_ids.add(pid)

        if REQUIRE_NIH_FOR_PAIR:
            for mc_game, nih_game in USED_TASK_PAIR_MAP.items():
                if mc_game in player_games and nih_game in player_games:
                    pair_ids.add(pid)
                    break
        else:
            if any(mc_game in player_games for mc_game in USED_TASK_PAIR_MAP):
                pair_ids.add(pid)

        if _has_test_retest(player, TEST_RETEST_GAMES, TEST_RETEST_MIN_SESSIONS):
            test_retest_ids.add(pid)

        if player_games & ICERACER_GAMES:
            iceracer_ids.add(pid)

        if REQUIRE_BM_SS_PAIR:
            if BM_SS_PAIR_GAMES.issubset(player_games):
                bm_ss_pair_ids.add(pid)
        else:
            if player_games & BM_SS_PAIR_GAMES:
                bm_ss_pair_ids.add(pid)

    other_study_ids = iceracer_ids | bm_ss_pair_ids

    return (
        pd_games,
        consented_ids,
        pd_ids,
        pair_ids,
        test_retest_ids,
        iceracer_ids,
        bm_ss_pair_ids,
        other_study_ids,
    )


def _font_for_width(width: float) -> int:
    if width < 0.06:
        return max(FONT_SIZE - 4, 8)
    if width < 0.08:
        return max(FONT_SIZE - 3, 9)
    if width < 0.11:
        return max(FONT_SIZE - 2, 10)
    if width < 0.14:
        return max(FONT_SIZE - 1, 11)
    return FONT_SIZE


def _add_box(ax, center, size, text, fontsize=None):
    x, y = center
    w, h = size
    if fontsize is None:
        fontsize = _font_for_width(w)
    pad = min(BOX_PAD, w * 0.08, h * 0.08)
    w_draw = max(w - 2 * pad, 0.001)
    h_draw = max(h - 2 * pad, 0.001)
    rect = FancyBboxPatch(
        (x - w_draw / 2, y - h_draw / 2),
        w_draw,
        h_draw,
        boxstyle=f"round,pad={pad}",
        linewidth=BOX_LINEWIDTH,
        edgecolor=BOX_EDGE_COLOR,
        facecolor=BOX_FACE_COLOR,
    )
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def _add_segment(ax, center, size, text, fontsize=None):
    x, y = center
    w, h = size
    if fontsize is None:
        fontsize = _font_for_width(w)
    rect = Rectangle(
        (x - w / 2, y - h / 2),
        w,
        h,
        linewidth=BOX_LINEWIDTH,
        edgecolor=BOX_EDGE_COLOR,
        facecolor=BOX_FACE_COLOR,
    )
    ax.add_patch(rect)
    ax.text(x, y, text, ha="center", va="center", fontsize=fontsize)


def _add_arrow(ax, start, end):
    arrow = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=16,
        linewidth=ARROW_LINEWIDTH,
        color=ARROW_COLOR,
    )
    ax.add_patch(arrow)


def draw_flowchart(output_dir: Path, counts: Dict[str, int]) -> None:
    fig, ax = plt.subplots(figsize=(FIG_WIDTH, FIG_HEIGHT))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    def _scaled_widths(values, total_width, gap, min_width=None):
        n = len(values)
        if n == 0:
            return []
        available = total_width - gap * (n - 1)
        available = max(available, 0.0)
        total = sum(values) if sum(values) > 0 else 1
        widths = [available * v / total for v in values]
        if min_width is None:
            return widths

        min_width = min(min_width, available / n if n else min_width)
        fixed = [i for i, w in enumerate(widths) if w < min_width]
        if not fixed:
            return widths
        widths = widths[:]
        for i in fixed:
            widths[i] = min_width
        remaining = available - sum(widths[i] for i in fixed)
        if remaining < 0:
            scale = available / sum(widths) if sum(widths) > 0 else 0.0
            return [w * scale for w in widths]
        remaining_indices = [i for i in range(n) if i not in fixed]
        remaining_total = sum(values[i] for i in remaining_indices) if remaining_indices else 1
        for i in remaining_indices:
            widths[i] = remaining * (values[i] / remaining_total)
        return widths

    left_edge = 0.05
    total_width = 0.90
    row1_gap = 0.0
    row2_gap = 0.0

    positions = {
        "pd": (0.5, 0.88),
        "no_useful": (0.0, 0.60),
        "other_only": (0.0, 0.60),
        "dropped": (0.0, 0.60),
        "current": (0.0, 0.60),
        "a_only": (0.0, 0.30),
        "both": (0.0, 0.30),
        "b_only": (0.0, 0.30),
    }
    sizes = {
        "pd": (total_width, 0.12),
        "no_useful": (0.0, 0.16),
        "other_only": (0.0, 0.16),
        "dropped": (0.0, 0.16),
        "current": (0.0, 0.16),
        "a_only": (0.0, 0.15),
        "both": (0.0, 0.14),
        "b_only": (0.0, 0.15),
    }

    row1_counts = [
        counts["pd_nonuseful"],
        counts["other_study_only"],
        counts["dropped_qc"],
        counts["current_analysis"],
    ]
    row1_widths = _scaled_widths(row1_counts, total_width, row1_gap)
    row1_centers = []
    cursor = left_edge
    for w in row1_widths:
        row1_centers.append(cursor + w / 2)
        cursor += w + row1_gap

    sizes["no_useful"] = (row1_widths[0], sizes["no_useful"][1])
    sizes["other_only"] = (row1_widths[1], sizes["other_only"][1])
    sizes["dropped"] = (row1_widths[2], sizes["dropped"][1])
    sizes["current"] = (row1_widths[3], sizes["current"][1])
    positions["no_useful"] = (row1_centers[0], positions["no_useful"][1])
    positions["other_only"] = (row1_centers[1], positions["other_only"][1])
    positions["dropped"] = (row1_centers[2], positions["dropped"][1])
    positions["current"] = (row1_centers[3], positions["current"][1])

    current_left = positions["current"][0] - sizes["current"][0] / 2
    current_width = sizes["current"][0]
    row2_counts = [counts["a_only"], counts["both"], counts["b_only"]]
    row2_widths = _scaled_widths(row2_counts, current_width, row2_gap)
    row2_centers = []
    cursor = current_left
    for w in row2_widths:
        row2_centers.append(cursor + w / 2)
        cursor += w + row2_gap

    sizes["a_only"] = (row2_widths[0], sizes["a_only"][1])
    sizes["both"] = (row2_widths[1], sizes["both"][1])
    sizes["b_only"] = (row2_widths[2], sizes["b_only"][1])
    positions["a_only"] = (row2_centers[0], positions["a_only"][1])
    positions["both"] = (row2_centers[1], positions["both"][1])
    positions["b_only"] = (row2_centers[2], positions["b_only"][1])

    _add_box(
        ax,
        positions["pd"],
        sizes["pd"],
        f"Contributed at least one PD minigame\nn = {counts['pd_minigame']}",
    )
    pd_only_label = (
        f"PD only\nn = {counts['pd_nonuseful']}"
        if sizes["no_useful"][0] >= 0.07
        else f"PD\nn = {counts['pd_nonuseful']}"
    )
    _add_segment(
        ax,
        positions["no_useful"],
        sizes["no_useful"],
        pd_only_label,
    )
    _add_segment(
        ax,
        positions["other_only"],
        sizes["other_only"],
        "Other-study only\n"
        f"n = {counts['other_study_only']}",
    )
    _add_segment(
        ax,
        positions["dropped"],
        sizes["dropped"],
        "Dropped out\n"
        f"n = {counts['dropped_qc']}",
    )
    _add_segment(
        ax,
        positions["current"],
        sizes["current"],
        "Current analysis\n"
        f"(A or B) n = {counts['current_analysis']}",
    )

    # Arrows
    pd_bottom = (positions["pd"][0], positions["pd"][1] - sizes["pd"][1] / 2)
    mid_y1 = 0.74
    row1_left = positions["no_useful"][0] - sizes["no_useful"][0] / 2
    row1_right = positions["current"][0] + sizes["current"][0] / 2
    ax.plot([pd_bottom[0], pd_bottom[0]], [pd_bottom[1], mid_y1], color=ARROW_COLOR, linewidth=ARROW_LINEWIDTH)
    ax.plot([row1_left, row1_right], [mid_y1, mid_y1], color=ARROW_COLOR, linewidth=ARROW_LINEWIDTH)

    no_useful_top = (positions["no_useful"][0], positions["no_useful"][1] + sizes["no_useful"][1] / 2)
    other_only_top = (positions["other_only"][0], positions["other_only"][1] + sizes["other_only"][1] / 2)
    dropped_top = (positions["dropped"][0], positions["dropped"][1] + sizes["dropped"][1] / 2)
    current_top = (positions["current"][0], positions["current"][1] + sizes["current"][1] / 2)

    _add_arrow(ax, (positions["no_useful"][0], mid_y1), no_useful_top)
    _add_arrow(ax, (positions["other_only"][0], mid_y1), other_only_top)
    _add_arrow(ax, (positions["dropped"][0], mid_y1), dropped_top)
    _add_arrow(ax, (positions["current"][0], mid_y1), current_top)

    current_bottom = (positions["current"][0], positions["current"][1] - sizes["current"][1] / 2)
    mid_y2 = 0.42
    row2_left = positions["a_only"][0] - sizes["a_only"][0] / 2
    row2_right = positions["b_only"][0] + sizes["b_only"][0] / 2
    ax.plot([current_bottom[0], current_bottom[0]], [current_bottom[1], mid_y2], color=ARROW_COLOR, linewidth=ARROW_LINEWIDTH)
    ax.plot([row2_left, row2_right], [mid_y2, mid_y2], color=ARROW_COLOR, linewidth=ARROW_LINEWIDTH)

    a_only_top = (positions["a_only"][0], positions["a_only"][1] + sizes["a_only"][1] / 2)
    both_top = (positions["both"][0], positions["both"][1] + sizes["both"][1] / 2)
    b_only_top = (positions["b_only"][0], positions["b_only"][1] + sizes["b_only"][1] / 2)

    _add_arrow(ax, (positions["a_only"][0], mid_y2), a_only_top)
    _add_arrow(ax, (positions["both"][0], mid_y2), both_top)
    _add_arrow(ax, (positions["b_only"][0], mid_y2), b_only_top)

    _add_segment(
        ax,
        positions["a_only"],
        sizes["a_only"],
        "A only\n"
        f"n = {counts['a_only']}",
    )
    _add_segment(
        ax,
        positions["both"],
        sizes["both"],
        "Both A and B\n"
        f"n = {counts['both']}",
    )
    _add_segment(
        ax,
        positions["b_only"],
        sizes["b_only"],
        "B only\n"
        f"n = {counts['b_only']}",
    )

    ax.text(
        0.5,
        0.08,
        "A = NIH-MC pairing (RT + Build Master–LSWM); B = MC-MC test-retest; "
        "Other-study only = ICERACER >=1 or BM+SS pair; Dropped = dropped out",
        ha="center",
        va="center",
        fontsize=FONT_SIZE - 1,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    png_path = output_dir / "Fig5.png"
    pdf_path = output_dir / "Fig5.pdf"
    plt.savefig(png_path, dpi=400, bbox_inches="tight")
    plt.savefig(pdf_path, dpi=400, bbox_inches="tight")
    plt.close()
    print(f"Saved flowchart to {png_path}")
    print(f"Saved flowchart PDF to {pdf_path}")


def main() -> None:
    warnings.filterwarnings("ignore")

    data_dir = project_root / "data"
    output_dir = project_root / "manuscript-1-figures" / "Fig5"
    output_dir.mkdir(parents=True, exist_ok=True)

    manager = GameDataManager.load_from_pickle(data_dir / "structures" / "merged_structure.pkl")
    if FILTER_TO_DEMOGRAPHICS:
        demo_pids = _load_demographic_pids(DEMOGRAPHICS_PATH, DEMOGRAPHICS_PID_COL)
        _filter_manager_by_pids(manager, demo_pids)

    (
        pd_games,
        consented_ids,
        pd_ids,
        pair_ids,
        test_retest_ids,
        iceracer_ids,
        bm_ss_pair_ids,
        other_study_ids,
    ) = compute_participant_sets(manager)

    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing cleaning config: {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    fig6_module = _load_module("Fig6", FIG_DIR / "Fig6.py")
    fig8_module = _load_module("Fig8", FIG_DIR / "Fig8.py")
    fig10_module = _load_module("Fig10", FIG_DIR / "Fig10.py")

    parity_pids = _compute_parity_pids(manager, fig6_module, config, fig10_module=fig10_module)
    reliability_pids = _compute_reliability_pids(manager, fig8_module, config)

    eligible_current_ids = pair_ids | test_retest_ids
    analysis_current_ids = parity_pids | reliability_pids
    dropped_qc_ids = eligible_current_ids - analysis_current_ids
    both_ids = parity_pids & reliability_pids
    a_only_ids = parity_pids - reliability_pids
    b_only_ids = reliability_pids - parity_pids
    other_study_only_ids = other_study_ids - eligible_current_ids
    pd_nonuseful_ids = pd_ids - eligible_current_ids - other_study_only_ids

    counts = {
        "consented": len(consented_ids),
        "pd_minigame": len(pd_ids),
        "used_task_pair": len(pair_ids),
        "used_task_test_retest": len(test_retest_ids),
        "iceracer": len(iceracer_ids),
        "bm_ss_pair": len(bm_ss_pair_ids),
        "other_study": len(other_study_ids),
        "other_study_only": len(other_study_only_ids),
        "pd_nonuseful": len(pd_nonuseful_ids),
        "current_eligible": len(eligible_current_ids),
        "current_analysis": len(analysis_current_ids),
        "dropped_qc": len(dropped_qc_ids),
        "a_only": len(a_only_ids),
        "b_only": len(b_only_ids),
        "both": len(both_ids),
        "analysis_parity": len(parity_pids),
        "analysis_reliability": len(reliability_pids),
    }

    print("Participant flow counts:")
    for key, value in counts.items():
        print(f"- {key}: {value}")
    print(f"PD minigames used for counts: {sorted(pd_games)}")
    print(f"Used task pair map: {USED_TASK_PAIR_MAP}")
    print(f"Test-retest games: {TEST_RETEST_GAMES} (min sessions = {TEST_RETEST_MIN_SESSIONS})")
    print(f"Require NIH for pair: {REQUIRE_NIH_FOR_PAIR}")
    print(f"Require BM+SS pair: {REQUIRE_BM_SS_PAIR}")
    print(f"Other-study only: {len(other_study_only_ids)}")
    print(f"Eligible for A or B (pre-QC): {len(eligible_current_ids)}")
    print(f"Current analysis (A or B, post-QC): {len(analysis_current_ids)}")
    print(f"Dropped out: {len(dropped_qc_ids)}")

    summary_rows = [
        {"label": "Consented (any data)", "count": counts["consented"]},
        {"label": "Contributed at least one PD minigame", "count": counts["pd_minigame"]},
        {"label": "PD minigame only (no A/B, no other study)", "count": counts["pd_nonuseful"]},
        {"label": "Other-study only (ICERACER >=1 or BM+SS pair)", "count": counts["other_study_only"]},
        {"label": "Dropped out", "count": counts["dropped_qc"]},
        {"label": "Current analysis (A or B)", "count": counts["current_analysis"]},
        {"label": "Module A only (NIH-MC pairing)", "count": counts["a_only"]},
        {"label": "Module B only (MC-MC test-retest)", "count": counts["b_only"]},
        {"label": "Both A and B", "count": counts["both"]},
    ]
    summary_df = pd.DataFrame(summary_rows)
    summary_path = output_dir / "Fig5_counts.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved counts table to {summary_path}")

    flags_df = pd.DataFrame({
        "PID": sorted(consented_ids),
        "has_pd_minigame": [pid in pd_ids for pid in sorted(consented_ids)],
        "module_a_nih_mc_pair": [pid in pair_ids for pid in sorted(consented_ids)],
        "module_b_mc_mc_testretest": [pid in test_retest_ids for pid in sorted(consented_ids)],
        "other_study_iceracer_any": [pid in iceracer_ids for pid in sorted(consented_ids)],
        "other_study_bm_ss_pair": [pid in bm_ss_pair_ids for pid in sorted(consented_ids)],
        "other_study_any": [pid in other_study_ids for pid in sorted(consented_ids)],
        "other_study_only": [pid in other_study_only_ids for pid in sorted(consented_ids)],
        "pd_nonuseful": [pid in pd_nonuseful_ids for pid in sorted(consented_ids)],
        "eligible_analysis_any": [pid in eligible_current_ids for pid in sorted(consented_ids)],
        "analysis_after_qc_any": [pid in analysis_current_ids for pid in sorted(consented_ids)],
        "analysis_dropped_qc": [pid in dropped_qc_ids for pid in sorted(consented_ids)],
        "module_a_after_qc": [pid in parity_pids for pid in sorted(consented_ids)],
        "module_b_after_qc": [pid in reliability_pids for pid in sorted(consented_ids)],
        "module_a_only": [pid in a_only_ids for pid in sorted(consented_ids)],
        "module_b_only": [pid in b_only_ids for pid in sorted(consented_ids)],
        "module_a_and_b": [pid in both_ids for pid in sorted(consented_ids)],
    })
    flags_path = output_dir / "Fig5_participant_flags.csv"
    flags_df.to_csv(flags_path, index=False)
    print(f"Saved participant flags to {flags_path}")

    draw_flowchart(output_dir, counts)


if __name__ == "__main__":
    main()
