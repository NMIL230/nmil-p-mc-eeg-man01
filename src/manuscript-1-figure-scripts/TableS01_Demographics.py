#!/usr/bin/env python3
"""
TableS01_Demographics.py

Generate Table S01 per-panel demographics summary for Figures 6–10.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

project_root = Path(__file__).resolve().parent.parent.parent
OUTPUT_DIR = project_root / "manuscript-1-figures" / "Tables"
PANEL_TABLE_PATH = (
    project_root
    / "manuscript-1-figures"
    / "Supplementary"
    / "Supplementary_Panel_Demographics_Table.csv"
)


def _format_float(val: float, sig: int = 2) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    val = float(val)
    if val == 0:
        return "0"
    return f"{val:.{sig}g}"


def _format_int(val: float) -> str:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "NA"
    return f"{int(val)}"


def _panel_label(fig: str, panel: str) -> str:
    if fig in {"Fig 6", "Fig 7"}:
        mapping = {
            "DCCS - Door Decipher": "DCCS - DD",
            "FICA - Barnyard Blast": "FICA - BB",
            "PCPS - Nether Knight": "PCPS - NK",
        }
        return mapping.get(panel, panel)
    if fig == "Fig 8":
        if "Form" in panel:
            form = panel.split("Form")[-1].strip()
            return f"RR - LSWM Form {form}"
        return "RR - LSWM"
    if fig in {"Fig 9", "Fig 10"}:
        mapping = {
            "Nether Knight": "NK - NK",
            "Door Decipher": "DD - DD",
            "Barnyard Blast": "BB - BB",
        }
        return mapping.get(panel, panel)
    return panel


def _sort_key(fig: str, panel: str) -> Tuple[int, int]:
    fig_order = {"Fig 6": 6, "Fig 7": 7, "Fig 8": 8, "Fig 9": 9, "Fig 10": 10}
    panel_order = {
        "Fig 6": ["DCCS - DD", "FICA - BB", "PCPS - NK"],
        "Fig 7": ["DCCS - DD", "FICA - BB", "PCPS - NK"],
        "Fig 8": ["RR - LSWM Form 1", "RR - LSWM Form 2"],
        "Fig 9": ["BB - BB", "DD - DD", "NK - NK"],
        "Fig 10": ["BB - BB", "DD - DD", "NK - NK"],
    }
    panel_list = panel_order.get(fig, [])
    panel_idx = panel_list.index(panel) if panel in panel_list else 999
    return (fig_order.get(fig, 999), panel_idx)


def main() -> int:
    if not PANEL_TABLE_PATH.exists():
        raise FileNotFoundError(
            f"Expected panel table at {PANEL_TABLE_PATH}. Run SupplementaryAnalysis.py first."
        )

    panel_df = pd.read_csv(PANEL_TABLE_PATH)
    rows: List[Dict[str, str]] = []
    for _, row in panel_df.iterrows():
        fig = row["Figure"]
        panel = _panel_label(fig, row["Panel"])
        rows.append(
            {
                "Figure": fig,
                "Panel": panel,
                "N": _format_int(row["N"]),
                "Age mean": _format_float(row["Age mean"]),
                "Age SD": _format_float(row["Age SD"]),
                "PD trials mean": _format_float(row["PD trials mean"]),
                "NIH trials mean": _format_float(row["NIH trials mean"]),
                "Female": _format_int(row["Female"]),
                "Male": _format_int(row["Male"]),
                "Epilepsy": _format_int(row["Epilepsy"]),
                "Medicated": _format_int(row["Medicated"]),
            }
        )

    table = pd.DataFrame(rows)
    table["_sort"] = table.apply(lambda r: _sort_key(r["Figure"], r["Panel"]), axis=1)
    table = table.sort_values("_sort").drop(columns=["_sort"])
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "TableS01_Demographics.csv"
    table.to_csv(csv_path, index=False)
    print(f"[INFO] Wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
