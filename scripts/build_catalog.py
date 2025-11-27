"""Build the bundled SCED catalog CSVs from the official NCES spreadsheet.

Download the current SCED file from https://nces.ed.gov/forum/sced.asp, then run:

    python scripts/build_catalog.py path/to/SCEDv13File_508.xlsx --version 13

Requires pandas and openpyxl. Writes sced_v<version>.csv and
sced_v<version>_archived.csv into sced_matcher/data/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "sced_matcher" / "data"


def _clean(df: pd.DataFrame, code_col: str) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "code": df[code_col].astype(str).str.strip().str.zfill(5),
            "title": df["Course Title"].astype(str).str.strip(),
            "description": df["Course Description"].astype(str).str.strip(),
            "change_status": df["Change Status"].astype(str).str.strip(),
        }
    )
    bad = out[~out["code"].str.fullmatch(r"\d{5}")]
    if not bad.empty:
        raise SystemExit(f"Unexpected codes:\n{bad}")
    if out["code"].duplicated().any():
        raise SystemExit(f"Duplicate codes: {out[out['code'].duplicated()]['code'].tolist()}")
    return out.sort_values("code").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("xlsx", type=Path)
    parser.add_argument("--version", required=True, help="SCED major version, e.g. 13")
    args = parser.parse_args()

    current_sheet = f"SCED {args.version}.0"
    current = pd.read_excel(args.xlsx, sheet_name=current_sheet, dtype=str)
    current = _clean(current, "SCED Course Code")

    archived = pd.read_excel(args.xlsx, sheet_name="SCED Archived Courses", header=1, dtype=str)
    archived = _clean(archived, "SCED Code")
    archived = archived[~archived["code"].isin(current["code"])]

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    current_path = DATA_DIR / f"sced_v{args.version}.csv"
    archived_path = DATA_DIR / f"sced_v{args.version}_archived.csv"
    current.to_csv(current_path, index=False)
    archived.to_csv(archived_path, index=False)
    print(f"Wrote {len(current)} courses to {current_path}")
    print(f"Wrote {len(archived)} archived courses to {archived_path}")


if __name__ == "__main__":
    main()
