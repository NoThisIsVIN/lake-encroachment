"""Audit & export flagged boundary, coverage, and quality issues from annotator CSVs.

Example CLI usage:
    uv run python -m src.data.export_flagged_issues \
        --labels-dir data/labels \
        --run full \
        --out-dir data/labels/issue_reports
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from src.data.compute_kappa import (
    LABEL_COLUMNS,
    REQUIRED_LABEL_COLUMNS,
    VALID_QUALITY_FLAGS,
    parse_quality_flags,
    serialize_quality_flags,
)

DEFAULT_LABELS_DIR = Path("data/labels")

FLAGGED_PATCH_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "lake_id",
    "split",
    "annotators",
    "human_labels",
    "quality_flags",
    "notes",
    "flag_count",
)

FLAGGED_LAKE_COLUMNS: tuple[str, ...] = (
    "lake_id",
    "split",
    "flagged_patch_count",
    "incorrect_boundary_count",
    "incomplete_waterbody_coverage_count",
    "not_a_waterbody_count",
    "pre_existing_buildings_count",
    "cloudy_or_artifact_count",
    "borderline_mud_vs_fill_count",
    "recommended_action",
)

_ANNOTATOR_STEM_RE = re.compile(r"^(?:.+_)?(annotator_[a-zA-Z0-9_-]+)$", re.IGNORECASE)


@dataclass(frozen=True)
class FlaggedIssuesReport:
    """Aggregated patch-level and lake-level quality/boundary flag audit report."""

    source_files: tuple[Path, ...]
    total_rows_read: int
    total_unique_patches: int
    flagged_patches: pd.DataFrame
    flagged_lakes_summary: pd.DataFrame
    flag_counts: dict[str, int]
    split_filter: str | None = None


def infer_annotator_from_path(path: str | Path) -> str:
    """Infer an annotator identifier from a label CSV filename."""
    stem = Path(path).stem
    match = _ANNOTATOR_STEM_RE.match(stem)
    if match:
        return match.group(1).lower()
    return stem


def discover_label_csvs(
    labels_dir: str | Path = DEFAULT_LABELS_DIR,
    *,
    run: str | None = None,
) -> list[Path]:
    """Discover annotator label CSVs inside labels_dir.

    When `run` is provided, matches `<run>_annotator_*.csv`.
    When `run` is omitted, matches `<run>_annotator_*.csv` and `annotator_*.csv`
    directly under `labels_dir` (ignoring subdirectories and generated report CSVs).
    """
    root = Path(labels_dir)
    if not root.exists() or not root.is_dir():
        return []

    run_clean = run.strip() if run is not None and run.strip() else None
    if run_clean is not None:
        return sorted(
            (p for p in root.glob(f"{run_clean}_annotator_*.csv") if p.is_file()),
            key=lambda p: p.name.lower(),
        )

    matched: list[Path] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not child.is_file() or child.suffix.lower() != ".csv":
            continue
        if _ANNOTATOR_STEM_RE.match(child.stem):
            matched.append(child)
    return matched


def _load_single_label_csv(path: str | Path) -> pd.DataFrame:
    """Load one annotator CSV (supporting both legacy 11-column and 12-column schemas)."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Label CSV not found: {csv_path}")

    if csv_path.stat().st_size == 0:
        return pd.DataFrame(columns=list(LABEL_COLUMNS))

    df = pd.read_csv(
        csv_path,
        dtype={
            "pair_id": str,
            "lake_id": str,
            "split": str,
            "human_label": str,
        },
        keep_default_na=False,
    )
    missing = [col for col in REQUIRED_LABEL_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Label CSV {csv_path} is missing required columns: {', '.join(missing)}"
        )

    df = df.copy()
    df["pair_id"] = df["pair_id"].astype(str).str.strip()
    df["lake_id"] = df["lake_id"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip()
    df["human_label"] = df["human_label"].astype(str).str.strip()

    if "quality_flags" not in df.columns:
        df["quality_flags"] = ""
    else:
        df["quality_flags"] = df["quality_flags"].apply(
            lambda v: ";".join(parse_quality_flags(v))
        )

    if "notes" not in df.columns:
        df["notes"] = ""
    else:
        df["notes"] = df["notes"].fillna("").astype(str).str.strip()

    inferred_annotator = infer_annotator_from_path(csv_path)
    if "annotator" not in df.columns:
        df["annotator"] = inferred_annotator
    else:
        ann_series = df["annotator"].fillna("").astype(str).str.strip()
        df["annotator"] = ann_series.where(ann_series != "", inferred_annotator)

    df = df.loc[df["pair_id"] != ""].drop_duplicates(subset=["pair_id"], keep="last")
    df["source_file"] = str(csv_path)
    return df.reset_index(drop=True)


def recommend_lake_action(flag_counts: Mapping[str, int]) -> str:
    """Choose the highest-priority recommended action for a flagged lake."""
    incorrect_boundary = int(flag_counts.get("incorrect_boundary", 0))
    incomplete_coverage = int(flag_counts.get("incomplete_waterbody_coverage", 0))
    not_a_waterbody = int(flag_counts.get("not_a_waterbody", 0))
    borderline = int(flag_counts.get("borderline_mud_vs_fill", 0))
    cloudy = int(flag_counts.get("cloudy_or_artifact", 0))
    pre_existing = int(flag_counts.get("pre_existing_buildings", 0))

    if incorrect_boundary > 0 or incomplete_coverage > 0:
        return "recheck_lake_boundary"
    if not_a_waterbody > 0:
        return "review_lake_exclusion"
    if borderline > 0:
        return "joint_adjudication"
    if cloudy > 0:
        return "review_imagery_quality"
    if pre_existing > 0:
        return "verify_rubric_no_change"
    return "review_flagged_patches"


def build_flagged_issues_report(
    label_paths: Sequence[str | Path],
    *,
    split: str | None = None,
) -> FlaggedIssuesReport:
    """Load annotator label CSVs and aggregate flagged patches and per-lake issue summaries."""
    resolved_paths = tuple(Path(p) for p in label_paths)
    frames: list[pd.DataFrame] = [_load_single_label_csv(p) for p in resolved_paths]

    split_norm = split.strip() if split is not None and split.strip() else None
    if split_norm is not None and split_norm.lower() == "all":
        split_norm = None

    if frames:
        combined = pd.concat(frames, ignore_index=True)
    else:
        combined = pd.DataFrame(columns=[*LABEL_COLUMNS, "source_file"])

    if split_norm is not None and not combined.empty:
        combined = combined.loc[combined["split"] == split_norm].reset_index(drop=True)

    total_rows_read = int(len(combined))
    total_unique_patches = (
        int(combined["pair_id"].nunique()) if not combined.empty else 0
    )

    empty_patches_df = pd.DataFrame(columns=list(FLAGGED_PATCH_COLUMNS))
    empty_lakes_df = pd.DataFrame(columns=list(FLAGGED_LAKE_COLUMNS))
    zero_flag_counts: dict[str, int] = {flag: 0 for flag in VALID_QUALITY_FLAGS}

    if combined.empty:
        return FlaggedIssuesReport(
            source_files=resolved_paths,
            total_rows_read=0,
            total_unique_patches=0,
            flagged_patches=empty_patches_df,
            flagged_lakes_summary=empty_lakes_df,
            flag_counts=zero_flag_counts,
            split_filter=split_norm,
        )

    combined["_parsed_flags"] = combined["quality_flags"].apply(parse_quality_flags)
    flagged_rows = combined.loc[combined["_parsed_flags"].map(len) > 0].copy()

    if flagged_rows.empty:
        return FlaggedIssuesReport(
            source_files=resolved_paths,
            total_rows_read=total_rows_read,
            total_unique_patches=total_unique_patches,
            flagged_patches=empty_patches_df,
            flagged_lakes_summary=empty_lakes_df,
            flag_counts=zero_flag_counts,
            split_filter=split_norm,
        )

    # Merge multi-annotator flagged entries cleanly per pair_id
    patch_records: list[dict[str, Any]] = []
    patch_flag_sets: list[set[str]] = []

    for pair_id, grp in flagged_rows.groupby("pair_id", sort=True):
        lake_ids = sorted(set(grp["lake_id"].astype(str)))
        if len(lake_ids) > 1:
            raise ValueError(
                f"Metadata mismatch for pair_id={pair_id!r}: differing lake_ids {lake_ids}."
            )
        splits = sorted(set(grp["split"].astype(str)))
        if len(splits) > 1:
            raise ValueError(
                f"Metadata mismatch for pair_id={pair_id!r}: differing splits {splits}."
            )

        # Deduplicate per annotator (keep last row if same annotator appeared in >1 file)
        grp_dedup = (
            grp.drop_duplicates(subset=["annotator"], keep="last")
            .sort_values(by=["annotator"], kind="mergesort")
        )

        annotators_list: list[str] = []
        label_entries: list[str] = []
        note_entries: list[str] = []
        merged_flags: set[str] = set()

        for _, row in grp_dedup.iterrows():
            ann = str(row["annotator"]).strip()
            lbl = str(row["human_label"]).strip()
            note = str(row["notes"]).strip()
            row_flags: list[str] = row["_parsed_flags"]

            annotators_list.append(ann)
            label_entries.append(f"{ann}:{lbl}")
            if note:
                note_entries.append(f"{ann}: {note}")
            merged_flags.update(row_flags)

        sorted_flags = sorted(merged_flags)
        patch_flag_sets.append(merged_flags)
        patch_records.append(
            {
                "pair_id": str(pair_id),
                "lake_id": lake_ids[0],
                "split": splits[0],
                "annotators": ";".join(annotators_list),
                "human_labels": ";".join(label_entries),
                "quality_flags": ";".join(sorted_flags),
                "notes": " | ".join(note_entries),
                "flag_count": int(len(sorted_flags)),
            }
        )

    flagged_patches_df = (
        pd.DataFrame(patch_records, columns=list(FLAGGED_PATCH_COLUMNS))
        .sort_values(
            by=["flag_count", "lake_id", "pair_id"],
            ascending=[False, True, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    # Overall counts per flag across unique flagged patches
    overall_flag_counts: dict[str, int] = {flag: 0 for flag in VALID_QUALITY_FLAGS}
    for flag_set in patch_flag_sets:
        for flag in sorted(flag_set):
            overall_flag_counts[flag] = overall_flag_counts.get(flag, 0) + 1

    # Per-lake aggregation sorted by boundary/coverage issue severity descending
    lake_records: list[dict[str, Any]] = []
    for lake_id, grp in flagged_patches_df.groupby("lake_id", sort=True):
        lake_splits = sorted(set(grp["split"].astype(str)))
        split_str = ";".join(lake_splits)

        per_flag_counts: dict[str, int] = {flag: 0 for flag in VALID_QUALITY_FLAGS}
        for raw_flags in grp["quality_flags"]:
            for flag in parse_quality_flags(raw_flags):
                if flag in per_flag_counts:
                    per_flag_counts[flag] += 1

        action = recommend_lake_action(per_flag_counts)
        lake_records.append(
            {
                "lake_id": str(lake_id),
                "split": split_str,
                "flagged_patch_count": int(len(grp)),
                "incorrect_boundary_count": per_flag_counts["incorrect_boundary"],
                "incomplete_waterbody_coverage_count": per_flag_counts[
                    "incomplete_waterbody_coverage"
                ],
                "not_a_waterbody_count": per_flag_counts["not_a_waterbody"],
                "pre_existing_buildings_count": per_flag_counts[
                    "pre_existing_buildings"
                ],
                "cloudy_or_artifact_count": per_flag_counts["cloudy_or_artifact"],
                "borderline_mud_vs_fill_count": per_flag_counts[
                    "borderline_mud_vs_fill"
                ],
                "recommended_action": action,
            }
        )

    lake_records.sort(
        key=lambda rec: (
            -(
                int(rec["incorrect_boundary_count"])
                + int(rec["incomplete_waterbody_coverage_count"])
            ),
            -int(rec["not_a_waterbody_count"]),
            -int(rec["borderline_mud_vs_fill_count"]),
            -int(rec["flagged_patch_count"]),
            -int(rec["cloudy_or_artifact_count"]),
            -int(rec["pre_existing_buildings_count"]),
            str(rec["lake_id"]),
        )
    )
    flagged_lakes_df = pd.DataFrame(lake_records, columns=list(FLAGGED_LAKE_COLUMNS))

    return FlaggedIssuesReport(
        source_files=resolved_paths,
        total_rows_read=total_rows_read,
        total_unique_patches=total_unique_patches,
        flagged_patches=flagged_patches_df,
        flagged_lakes_summary=flagged_lakes_df,
        flag_counts=overall_flag_counts,
        split_filter=split_norm,
    )


def write_flagged_issues_reports(
    report: FlaggedIssuesReport,
    out_dir: str | Path,
) -> tuple[Path, Path]:
    """Write flagged_patches.csv and flagged_lakes_summary.csv to out_dir."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    patches_csv = out_path / "flagged_patches.csv"
    lakes_csv = out_path / "flagged_lakes_summary.csv"

    report.flagged_patches.to_csv(patches_csv, index=False)
    report.flagged_lakes_summary.to_csv(lakes_csv, index=False)
    return patches_csv, lakes_csv


def format_console_summary(
    report: FlaggedIssuesReport,
    *,
    patches_csv: Path | None = None,
    lakes_csv: Path | None = None,
) -> str:
    """Format a concise console audit summary of flagged boundary & quality issues."""
    lines: list[str] = [
        "=== Flagged Boundary & Quality Issues Audit Report ===",
        f"Source CSVs scanned : {len(report.source_files)} "
        f"({', '.join(p.name for p in report.source_files)})",
        f"Split filter        : {report.split_filter or 'all'}",
        f"Total label rows    : {report.total_rows_read} "
        f"(unique patches: {report.total_unique_patches})",
        f"Flagged patches     : {len(report.flagged_patches)} "
        f"across {len(report.flagged_lakes_summary)} lake(s)",
        "",
        "--- Flag Counts (unique patches) ---",
    ]
    for flag, count in report.flag_counts.items():
        lines.append(f"  {flag:<32}: {count}")

    if not report.flagged_lakes_summary.empty:
        lines.extend(
            [
                "",
                "--- Flagged Lakes Summary (sorted by boundary/coverage severity) ---",
                report.flagged_lakes_summary.to_string(index=False),
            ]
        )
    else:
        lines.extend(["", "No quality or boundary flags recorded across scanned patches."])

    if patches_csv is not None and lakes_csv is not None:
        lines.extend(
            [
                "",
                f"Wrote flagged patches CSV : {patches_csv}",
                f"Wrote flagged lakes CSV   : {lakes_csv}",
            ]
        )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Audit annotator label CSVs and export flagged_patches.csv and "
            "flagged_lakes_summary.csv for boundary, coverage, and quality issues."
        )
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=DEFAULT_LABELS_DIR,
        help="Directory containing annotator label CSVs (default: data/labels).",
    )
    parser.add_argument(
        "--run",
        default=None,
        help="Optional run prefix filter (e.g. 'full' or 'pilot') matching <run>_annotator_*.csv.",
    )
    parser.add_argument(
        "--label-files",
        nargs="+",
        type=Path,
        default=None,
        help="Explicit list of label CSV paths to audit (overrides --labels-dir scanning).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help=(
            "Output directory for flagged_patches.csv and flagged_lakes_summary.csv "
            "(default: <labels-dir>/issue_reports)."
        ),
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Optional split filter ('train' or 'test'; omit or 'all' for all splits).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.label_files:
        label_paths = [Path(p) for p in args.label_files]
    else:
        label_paths = discover_label_csvs(args.labels_dir, run=args.run)

    if not label_paths:
        run_note = f" matching run={args.run!r}" if args.run else ""
        print(f"No labelled CSV files found in {args.labels_dir}{run_note}.")
        return 0

    report = build_flagged_issues_report(label_paths, split=args.split)
    out_dir = (
        args.out_dir
        if args.out_dir is not None
        else Path(args.labels_dir) / "issue_reports"
    )
    patches_csv, lakes_csv = write_flagged_issues_reports(report, out_dir)
    print(
        format_console_summary(
            report,
            patches_csv=patches_csv,
            lakes_csv=lakes_csv,
        )
    )
    return 0


__all__ = [
    "DEFAULT_LABELS_DIR",
    "FLAGGED_LAKE_COLUMNS",
    "FLAGGED_PATCH_COLUMNS",
    "LABEL_COLUMNS",
    "VALID_QUALITY_FLAGS",
    "FlaggedIssuesReport",
    "build_arg_parser",
    "build_flagged_issues_report",
    "discover_label_csvs",
    "format_console_summary",
    "infer_annotator_from_path",
    "main",
    "parse_quality_flags",
    "recommend_lake_action",
    "serialize_quality_flags",
    "write_flagged_issues_reports",
]


if __name__ == "__main__":
    sys.exit(main())
