"""Independent dual-annotation Cohen's Kappa & adjudication tool.

Example CLI usage:
    uv run python -m src.data.compute_kappa \
        --annotator-a data/labels/full_annotator_a.csv \
        --annotator-b data/labels/full_annotator_b.csv \
        --split test \
        --out-disagreements data/labels/test_disagreements.csv
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

TARGET_CLASSES: tuple[str, ...] = (
    "no_change",
    "seasonal",
    "weeds",
    "construction",
)
DISCARD_LABEL = "discard"
ALL_CLASSES: tuple[str, ...] = (*TARGET_CLASSES, DISCARD_LABEL)
RUBRIC_KAPPA_TARGET = 0.80

VALID_QUALITY_FLAGS: tuple[str, ...] = (
    "incorrect_boundary",
    "incomplete_waterbody_coverage",
    "not_a_waterbody",
    "pre_existing_buildings",
    "cloudy_or_artifact",
    "borderline_mud_vs_fill",
)

LABEL_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "lake_id",
    "split",
    "t1_year",
    "t2_year",
    "t3_year",
    "auto_class",
    "human_label",
    "quality_flags",
    "notes",
    "annotator",
    "timestamp_utc",
)

REQUIRED_LABEL_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "lake_id",
    "split",
    "human_label",
)

DISAGREEMENT_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "lake_id",
    "split",
    "t1_year",
    "t2_year",
    "t3_year",
    "auto_class",
    "label_a",
    "label_b",
    "quality_flags_a",
    "quality_flags_b",
    "notes_a",
    "notes_b",
    "adjudicated_label",
    "adjudication_notes",
)


@dataclass(frozen=True)
class KappaResult:
    """Exact unweighted Cohen's Kappa summary across a fixed class taxonomy."""

    n_evaluated: int
    n_agree: int
    n_disagree: int
    observed_agreement: float
    expected_agreement: float
    kappa: float
    classes: tuple[str, ...]
    confusion_matrix: pd.DataFrame
    passes_target: bool
    target_kappa: float


@dataclass(frozen=True)
class DualAnnotationReport:
    """Full dual-annotation comparison report including per-lake stats and disagreements."""

    overall: KappaResult
    per_lake: pd.DataFrame
    disagreements: pd.DataFrame
    n_annotator_a_rows: int
    n_annotator_b_rows: int
    n_common_pairs_before_discard_filter: int
    n_only_a: int
    n_only_b: int
    n_excluded_both_discard: int
    n_excluded_one_discard: int
    split_filter: str | None
    include_discard: bool
    flag_summary: dict[str, dict[str, int]] = field(default_factory=dict)
    n_flagged_a: int = 0
    n_flagged_b: int = 0
    n_flagged_union: int = 0


def parse_quality_flags(raw: Any) -> list[str]:
    """Parse a semicolon-separated quality_flags string (or iterable) into unique flag IDs."""
    if raw is None:
        return []
    if isinstance(raw, str):
        tokens = [part.strip() for part in raw.split(";")]
        return list(dict.fromkeys(tok for tok in tokens if tok))
    if isinstance(raw, Iterable) and not isinstance(raw, (bytes, bytearray)):
        tokens: list[str] = []
        for item in raw:
            if item is None:
                continue
            try:
                if pd.isna(item):
                    continue
            except (TypeError, ValueError):
                pass
            for part in str(item).split(";"):
                cleaned = part.strip()
                if cleaned:
                    tokens.append(cleaned)
        return list(dict.fromkeys(tokens))
    try:
        if pd.isna(raw):
            return []
    except (TypeError, ValueError):
        pass
    tokens = [part.strip() for part in str(raw).split(";")]
    return list(dict.fromkeys(tok for tok in tokens if tok))


def serialize_quality_flags(
    flags: Sequence[str] | Iterable[str] | str | None,
    *,
    validate: bool = True,
) -> str:
    """Deduplicate, optionally validate, sort alphabetically, and join flags with ';'."""
    parsed = parse_quality_flags(flags)
    if validate:
        unknown = sorted(f for f in parsed if f not in VALID_QUALITY_FLAGS)
        if unknown:
            raise ValueError(
                f"Unknown quality_flags {unknown}; expected subset of {VALID_QUALITY_FLAGS}."
            )
    return ";".join(sorted(parsed))


def _normalize_quality_flags_str(raw: Any) -> str:
    """Normalize a raw quality_flags value into a clean semicolon-joined string."""
    return ";".join(parse_quality_flags(raw))


def compute_flag_summary(
    flags_a: Sequence[Any],
    flags_b: Sequence[Any],
    canonical_flags: Sequence[str] = VALID_QUALITY_FLAGS,
) -> tuple[dict[str, dict[str, int]], int, int, int]:
    """Compute per-flag counts for Annotator A, Annotator B, and Union across paired rows."""
    if len(flags_a) != len(flags_b):
        raise ValueError(
            f"Flag sequences must have equal length (got {len(flags_a)} vs {len(flags_b)})."
        )

    summary: dict[str, dict[str, int]] = {
        flag: {"annotator_a": 0, "annotator_b": 0, "union": 0}
        for flag in canonical_flags
    }
    n_flagged_a = 0
    n_flagged_b = 0
    n_flagged_union = 0

    for raw_a, raw_b in zip(flags_a, flags_b):
        set_a = set(parse_quality_flags(raw_a))
        set_b = set(parse_quality_flags(raw_b))
        union_ab = set_a | set_b

        if set_a:
            n_flagged_a += 1
        if set_b:
            n_flagged_b += 1
        if union_ab:
            n_flagged_union += 1

        for flag in sorted(union_ab):
            if flag not in summary:
                summary[flag] = {"annotator_a": 0, "annotator_b": 0, "union": 0}
            if flag in set_a:
                summary[flag]["annotator_a"] += 1
            if flag in set_b:
                summary[flag]["annotator_b"] += 1
            summary[flag]["union"] += 1

    return summary, n_flagged_a, n_flagged_b, n_flagged_union


def compute_cohens_kappa(
    labels_a: Sequence[str],
    labels_b: Sequence[str],
    classes: Sequence[str] = TARGET_CLASSES,
    target_kappa: float = RUBRIC_KAPPA_TARGET,
) -> KappaResult:
    """Compute exact unweighted Cohen's Kappa using pure NumPy/pandas.

    Formula:
        kappa = (p_o - p_e) / (1 - p_e)

    Edge-case handling:
        When p_e == 1.0 (both annotators assign the exact same single class to every
        sample, so p_o == 1.0 and 1 - p_e == 0.0), returns kappa = 1.0 for perfect
        agreement rather than NaN or ZeroDivisionError.
    """
    arr_a = [str(v).strip() for v in labels_a]
    arr_b = [str(v).strip() for v in labels_b]

    if len(arr_a) != len(arr_b):
        raise ValueError(
            f"Label sequences must have equal length (got {len(arr_a)} vs {len(arr_b)})."
        )

    n = len(arr_a)
    if n == 0:
        raise ValueError("Cannot compute Cohen's Kappa on zero paired samples.")

    class_tuple = tuple(dict.fromkeys(str(c).strip() for c in classes))
    if not class_tuple:
        raise ValueError("classes must contain at least one class label.")

    class_to_idx = {cls: idx for idx, cls in enumerate(class_tuple)}
    unknown_a = sorted({v for v in arr_a if v not in class_to_idx})
    unknown_b = sorted({v for v in arr_b if v not in class_to_idx})
    if unknown_a or unknown_b:
        raise ValueError(
            f"Encountered labels outside taxonomy {class_tuple}: "
            f"annotator_a={unknown_a}, annotator_b={unknown_b}."
        )

    k = len(class_tuple)
    cm = np.zeros((k, k), dtype=np.int64)
    idx_a = np.fromiter((class_to_idx[v] for v in arr_a), dtype=np.int64, count=n)
    idx_b = np.fromiter((class_to_idx[v] for v in arr_b), dtype=np.int64, count=n)
    np.add.at(cm, (idx_a, idx_b), 1)

    n_agree = int(np.trace(cm))
    n_disagree = int(n - n_agree)
    p_o = float(n_agree) / float(n)

    row_marginals = cm.sum(axis=1, dtype=np.float64) / float(n)
    col_marginals = cm.sum(axis=0, dtype=np.float64) / float(n)
    p_e = float(np.dot(row_marginals, col_marginals))

    denom = 1.0 - p_e
    if math.isclose(denom, 0.0, abs_tol=1e-12):
        kappa = 1.0 if math.isclose(p_o, 1.0, abs_tol=1e-12) else 0.0
    else:
        kappa = (p_o - p_e) / denom

    cm_df = pd.DataFrame(
        cm,
        index=pd.Index(class_tuple, name="annotator_a"),
        columns=pd.Index(class_tuple, name="annotator_b"),
    )

    return KappaResult(
        n_evaluated=n,
        n_agree=n_agree,
        n_disagree=n_disagree,
        observed_agreement=p_o,
        expected_agreement=p_e,
        kappa=float(kappa),
        classes=class_tuple,
        confusion_matrix=cm_df,
        passes_target=bool(kappa >= target_kappa - 1e-12),
        target_kappa=float(target_kappa),
    )


def load_annotator_csv(path: str | Path) -> pd.DataFrame:
    """Load an annotator CSV and validate its minimum required columns."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Annotator label CSV not found: {csv_path}")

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
            f"Annotator CSV {csv_path} is missing required columns: {', '.join(missing)}"
        )

    df = df.copy()
    df["pair_id"] = df["pair_id"].astype(str).str.strip()
    df["lake_id"] = df["lake_id"].astype(str).str.strip()
    df["split"] = df["split"].astype(str).str.strip()
    df["human_label"] = df["human_label"].astype(str).str.strip()
    if "quality_flags" not in df.columns:
        df["quality_flags"] = ""
    else:
        df["quality_flags"] = df["quality_flags"].apply(_normalize_quality_flags_str)
    if "notes" not in df.columns:
        df["notes"] = ""
    else:
        df["notes"] = df["notes"].fillna("").astype(str)

    df = df.drop_duplicates(subset=["pair_id"], keep="last").reset_index(drop=True)
    return df


def evaluate_dual_annotations(
    df_a: pd.DataFrame,
    df_b: pd.DataFrame,
    *,
    split: str | None = None,
    include_discard: bool = False,
    target_kappa: float = RUBRIC_KAPPA_TARGET,
) -> DualAnnotationReport:
    """Align Annotator A & B labels on pair_id, compute Kappa, per-lake stats, and disagreements."""
    for name, frame in (("annotator_a", df_a), ("annotator_b", df_b)):
        missing = [col for col in REQUIRED_LABEL_COLUMNS if col not in frame.columns]
        if missing:
            raise ValueError(
                f"{name} DataFrame is missing required columns: {', '.join(missing)}"
            )

    a = df_a.copy()
    b = df_b.copy()
    for frame in (a, b):
        frame["pair_id"] = frame["pair_id"].astype(str).str.strip()
        frame["lake_id"] = frame["lake_id"].astype(str).str.strip()
        frame["split"] = frame["split"].astype(str).str.strip()
        frame["human_label"] = frame["human_label"].astype(str).str.strip()
        if "quality_flags" not in frame.columns:
            frame["quality_flags"] = ""
        else:
            frame["quality_flags"] = frame["quality_flags"].apply(
                _normalize_quality_flags_str
            )
        if "notes" not in frame.columns:
            frame["notes"] = ""
        else:
            frame["notes"] = frame["notes"].fillna("").astype(str)

    a = a.drop_duplicates(subset=["pair_id"], keep="last")
    b = b.drop_duplicates(subset=["pair_id"], keep="last")

    split_norm = split.strip() if split is not None and split.strip() else None
    if split_norm is not None and split_norm.lower() != "all":
        a = a.loc[a["split"] == split_norm]
        b = b.loc[b["split"] == split_norm]
    else:
        split_norm = None

    ids_a = set(a["pair_id"])
    ids_b = set(b["pair_id"])
    n_only_a = len(ids_a - ids_b)
    n_only_b = len(ids_b - ids_a)

    merged = pd.merge(
        a,
        b,
        on="pair_id",
        how="inner",
        suffixes=("_a", "_b"),
    )
    n_common_before = int(len(merged))
    if n_common_before == 0:
        raise ValueError(
            "No overlapping pair_id rows found between Annotator A and Annotator B"
            + (f" for split={split_norm!r}." if split_norm else ".")
        )

    # Verify lake_id / split metadata consistency across both files
    lake_mismatch = merged["lake_id_a"] != merged["lake_id_b"]
    if lake_mismatch.any():
        bad_ids = merged.loc[lake_mismatch, "pair_id"].tolist()[:5]
        raise ValueError(
            f"Metadata mismatch: differing lake_id across annotators for pair_ids {bad_ids}."
        )
    split_mismatch = merged["split_a"] != merged["split_b"]
    if split_mismatch.any():
        bad_ids = merged.loc[split_mismatch, "pair_id"].tolist()[:5]
        raise ValueError(
            f"Metadata mismatch: differing split across annotators for pair_ids {bad_ids}."
        )

    # Summarize quality & boundary flags across all common pairs in this split
    # (before discard exclusion, so 'Flag & Discard' boundary issues are always visible).
    flag_summary, n_flagged_a, n_flagged_b, n_flagged_union = compute_flag_summary(
        merged["quality_flags_a"].tolist(),
        merged["quality_flags_b"].tolist(),
    )

    classes = ALL_CLASSES if include_discard else TARGET_CLASSES

    both_discard_mask = (merged["human_label_a"] == DISCARD_LABEL) & (
        merged["human_label_b"] == DISCARD_LABEL
    )
    one_discard_mask = (merged["human_label_a"] == DISCARD_LABEL) ^ (
        merged["human_label_b"] == DISCARD_LABEL
    )

    if include_discard:
        eval_df = merged.copy()
        n_excl_both = 0
        n_excl_one = 0
    else:
        n_excl_both = int(both_discard_mask.sum())
        n_excl_one = int(one_discard_mask.sum())
        eval_df = merged.loc[~(both_discard_mask | one_discard_mask)].copy()

    if eval_df.empty:
        raise ValueError(
            "Zero paired annotations remain after excluding 'discard' labels. "
            "Pass --include-discard to inspect discard-only pairs."
        )

    overall = compute_cohens_kappa(
        eval_df["human_label_a"].tolist(),
        eval_df["human_label_b"].tolist(),
        classes=classes,
        target_kappa=target_kappa,
    )

    # Per-lake agreement & kappa breakdown
    per_lake_rows: list[dict[str, object]] = []
    for lake_id, grp in eval_df.groupby("lake_id_a", sort=True):
        lake_res = compute_cohens_kappa(
            grp["human_label_a"].tolist(),
            grp["human_label_b"].tolist(),
            classes=classes,
            target_kappa=target_kappa,
        )
        per_lake_rows.append(
            {
                "lake_id": str(lake_id),
                "n_pairs": lake_res.n_evaluated,
                "n_agree": lake_res.n_agree,
                "n_disagree": lake_res.n_disagree,
                "agreement_pct": round(lake_res.observed_agreement * 100.0, 2),
                "cohens_kappa": round(lake_res.kappa, 4),
            }
        )
    per_lake_df = pd.DataFrame(per_lake_rows)

    # Disagreements DataFrame for joint adjudication
    disagree_raw = eval_df.loc[
        eval_df["human_label_a"] != eval_df["human_label_b"]
    ].copy()

    def _pick_meta(frame: pd.DataFrame, base_col: str) -> pd.Series:
        col_a = f"{base_col}_a"
        if col_a in frame.columns:
            return frame[col_a]
        if base_col in frame.columns:
            return frame[base_col]
        return pd.Series([""] * len(frame), index=frame.index)

    empty_col = pd.Series([""] * len(disagree_raw), index=disagree_raw.index)
    disagreements_df = (
        pd.DataFrame(
            {
                "pair_id": disagree_raw["pair_id"].astype(str),
                "lake_id": disagree_raw["lake_id_a"].astype(str),
                "split": disagree_raw["split_a"].astype(str),
                "t1_year": _pick_meta(disagree_raw, "t1_year"),
                "t2_year": _pick_meta(disagree_raw, "t2_year"),
                "t3_year": _pick_meta(disagree_raw, "t3_year"),
                "auto_class": _pick_meta(disagree_raw, "auto_class"),
                "label_a": disagree_raw["human_label_a"].astype(str),
                "label_b": disagree_raw["human_label_b"].astype(str),
                "quality_flags_a": disagree_raw["quality_flags_a"].astype(str),
                "quality_flags_b": disagree_raw["quality_flags_b"].astype(str),
                "notes_a": disagree_raw["notes_a"].astype(str),
                "notes_b": disagree_raw["notes_b"].astype(str),
                "adjudicated_label": empty_col,
                "adjudication_notes": empty_col,
            },
            columns=list(DISAGREEMENT_COLUMNS),
        )
        .sort_values(by=["lake_id", "pair_id"], kind="mergesort")
        .reset_index(drop=True)
    )

    return DualAnnotationReport(
        overall=overall,
        per_lake=per_lake_df,
        disagreements=disagreements_df,
        n_annotator_a_rows=int(len(a)),
        n_annotator_b_rows=int(len(b)),
        n_common_pairs_before_discard_filter=n_common_before,
        n_only_a=n_only_a,
        n_only_b=n_only_b,
        n_excluded_both_discard=n_excl_both,
        n_excluded_one_discard=n_excl_one,
        split_filter=split_norm,
        include_discard=include_discard,
        flag_summary=flag_summary,
        n_flagged_a=n_flagged_a,
        n_flagged_b=n_flagged_b,
        n_flagged_union=n_flagged_union,
    )


def format_report(report: DualAnnotationReport) -> str:
    """Format a human-readable CLI report including pass/fail verdict against >= 0.80."""
    res = report.overall
    verdict = "PASS" if res.passes_target else "FAIL"
    comparator = ">=" if res.passes_target else "<"

    lines: list[str] = [
        "=== Dual-Annotation Inter-Annotator Agreement Report ===",
        f"Split filter      : {report.split_filter or 'all'}",
        f"Classes evaluated : {', '.join(res.classes)} (include_discard={report.include_discard})",
        f"Annotator A rows  : {report.n_annotator_a_rows} (unmatched only in A: {report.n_only_a})",
        f"Annotator B rows  : {report.n_annotator_b_rows} (unmatched only in B: {report.n_only_b})",
        f"Common pairs      : {report.n_common_pairs_before_discard_filter}",
    ]

    if not report.include_discard:
        lines.append(
            f"Excluded discard  : {report.n_excluded_both_discard} both-discard, "
            f"{report.n_excluded_one_discard} single-annotator discard"
        )
        if report.n_excluded_one_discard > 0:
            lines.append(
                "  NOTE: Re-run with --include-discard to inspect single-annotator "
                "discard conflicts in the adjudication CSV."
            )

    lines.extend(
        [
            "",
            f"Evaluated pairs   : {res.n_evaluated} "
            f"(agree={res.n_agree}, disagree={res.n_disagree})",
            f"Overall agreement : {res.observed_agreement * 100.0:.2f}% "
            f"(p_o={res.observed_agreement:.4f}, p_e={res.expected_agreement:.4f})",
            f"Cohen's Kappa     : {res.kappa:.4f}",
            f"Rubric Check      : {verdict} "
            f"(kappa={res.kappa:.4f} {comparator} {res.target_kappa:.2f} target)",
            "",
            "--- Confusion Matrix (rows=annotator_a, cols=annotator_b) ---",
            res.confusion_matrix.to_string(),
            "",
            "--- Per-Lake Agreement ---",
            report.per_lake.to_string(index=False),
        ]
    )

    if report.flag_summary:
        flag_rows = [
            {
                "quality_flag": flag,
                "annotator_a": int(counts.get("annotator_a", 0)),
                "annotator_b": int(counts.get("annotator_b", 0)),
                "union": int(counts.get("union", 0)),
            }
            for flag, counts in report.flag_summary.items()
        ]
        flag_df = pd.DataFrame(flag_rows)
        lines.extend(
            [
                "",
                "--- Quality & Boundary Flags Summary "
                f"(common pairs, n={report.n_common_pairs_before_discard_filter}) ---",
                flag_df.to_string(index=False),
                f"Flagged patches (>= 1 flag): "
                f"A={report.n_flagged_a}, B={report.n_flagged_b}, "
                f"Union={report.n_flagged_union}",
            ]
        )

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Compute unweighted Cohen's Kappa, confusion matrix, per-lake agreement, "
            "and adjudication disagreements CSV across two independent annotator files."
        )
    )
    parser.add_argument(
        "--annotator-a",
        required=True,
        type=Path,
        help="Path to Annotator A label CSV (e.g. data/labels/full_annotator_a.csv).",
    )
    parser.add_argument(
        "--annotator-b",
        required=True,
        type=Path,
        help="Path to Annotator B label CSV (e.g. data/labels/full_annotator_b.csv).",
    )
    parser.add_argument(
        "--split",
        default=None,
        help="Optional split filter ('test' or 'train'; omit or pass 'all' for all splits).",
    )
    parser.add_argument(
        "--include-discard",
        action="store_true",
        help="Include 'discard' as a 5th class (default evaluates only the 4 target classes).",
    )
    parser.add_argument(
        "--out-disagreements",
        default=None,
        type=Path,
        help="Optional path to write disagreements CSV for joint adjudication.",
    )
    parser.add_argument(
        "--target-kappa",
        default=RUBRIC_KAPPA_TARGET,
        type=float,
        help=f"Rubric Kappa pass threshold (default: {RUBRIC_KAPPA_TARGET:.2f}).",
    )
    parser.add_argument(
        "--fail-below-target",
        action="store_true",
        help="Exit with non-zero status code (1) if Cohen's Kappa falls below --target-kappa.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    df_a = load_annotator_csv(args.annotator_a)
    df_b = load_annotator_csv(args.annotator_b)

    report = evaluate_dual_annotations(
        df_a,
        df_b,
        split=args.split,
        include_discard=bool(args.include_discard),
        target_kappa=float(args.target_kappa),
    )

    print(format_report(report))

    if args.out_disagreements is not None:
        out_path: Path = args.out_disagreements
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report.disagreements.to_csv(out_path, index=False)
        print(
            f"\nWrote {len(report.disagreements)} disagreements to: {out_path}"
        )

    if args.fail_below_target and not report.overall.passes_target:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
