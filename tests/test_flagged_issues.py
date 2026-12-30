"""Comprehensive tests for quality_flags support in compute_kappa.py and export_flagged_issues.py."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from src.data import compute_kappa as ck
from src.data import export_flagged_issues as efi


def _make_label_row(
    pair_id: str,
    lake_id: str,
    split: str,
    human_label: str,
    annotator: str,
    *,
    notes: str = "",
    quality_flags: str | None = None,
    include_flags_col: bool = True,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "pair_id": pair_id,
        "lake_id": lake_id,
        "split": split,
        "t1_year": 2019,
        "t2_year": 2021,
        "t3_year": 2023,
        "auto_class": "construction",
        "human_label": human_label,
    }
    if include_flags_col:
        row["quality_flags"] = "" if quality_flags is None else quality_flags
    row.update(
        {
            "notes": notes,
            "annotator": annotator,
            "timestamp_utc": "2026-02-01T12:00:00Z",
        }
    )
    return row


# ---------------------------------------------------------------------------
# 1. Canonical constants & flag parsing/serialization helpers
# ---------------------------------------------------------------------------


def test_canonical_quality_flags_and_schema_constants() -> None:
    expected_flags = (
        "incorrect_boundary",
        "incomplete_waterbody_coverage",
        "not_a_waterbody",
        "pre_existing_buildings",
        "cloudy_or_artifact",
        "borderline_mud_vs_fill",
    )
    assert ck.VALID_QUALITY_FLAGS == expected_flags
    assert efi.VALID_QUALITY_FLAGS == expected_flags
    assert len(ck.LABEL_COLUMNS) == 12
    assert ck.LABEL_COLUMNS == (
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
    assert efi.LABEL_COLUMNS == ck.LABEL_COLUMNS
    assert "quality_flags_a" in ck.DISAGREEMENT_COLUMNS
    assert "quality_flags_b" in ck.DISAGREEMENT_COLUMNS


def test_parse_and_serialize_quality_flags() -> None:
    assert ck.parse_quality_flags(None) == []
    assert ck.parse_quality_flags("") == []
    assert ck.parse_quality_flags("   ; ; ") == []
    assert ck.parse_quality_flags(float("nan")) == []
    assert ck.parse_quality_flags("incorrect_boundary; cloudy_or_artifact; incorrect_boundary") == [
        "incorrect_boundary",
        "cloudy_or_artifact",
    ]
    assert ck.serialize_quality_flags(
        ["incorrect_boundary", "borderline_mud_vs_fill", "incorrect_boundary"]
    ) == "borderline_mud_vs_fill;incorrect_boundary"

    with pytest.raises(ValueError, match="Unknown quality_flags"):
        ck.serialize_quality_flags(["made_up_flag"])


# ---------------------------------------------------------------------------
# 2. compute_kappa.py: legacy 11-col & new 12-col CSVs + flag_summary
# ---------------------------------------------------------------------------


def test_compute_kappa_legacy_11_column_csvs_backwards_compatible(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows_a = [
        _make_label_row(
            "p1", "guntur_a", "test", "no_change", "annotator_a", include_flags_col=False
        ),
        _make_label_row(
            "p2", "guntur_a", "test", "seasonal", "annotator_a", include_flags_col=False
        ),
        _make_label_row(
            "p3",
            "guntur_b",
            "test",
            "construction",
            "annotator_a",
            notes="roofs",
            include_flags_col=False,
        ),
        _make_label_row(
            "p4", "guntur_b", "test", "weeds", "annotator_a", include_flags_col=False
        ),
    ]
    rows_b = [
        _make_label_row(
            "p1", "guntur_a", "test", "no_change", "annotator_b", include_flags_col=False
        ),
        _make_label_row(
            "p2",
            "guntur_a",
            "test",
            "construction",
            "annotator_b",
            notes="looks filled",
            include_flags_col=False,
        ),
        _make_label_row(
            "p3",
            "guntur_b",
            "test",
            "construction",
            "annotator_b",
            notes="roofs",
            include_flags_col=False,
        ),
        _make_label_row(
            "p4", "guntur_b", "test", "weeds", "annotator_b", include_flags_col=False
        ),
    ]
    csv_a = tmp_path / "legacy_annotator_a.csv"
    csv_b = tmp_path / "legacy_annotator_b.csv"
    out_dis = tmp_path / "legacy_disagreements.csv"
    pd.DataFrame(rows_a).to_csv(csv_a, index=False)
    pd.DataFrame(rows_b).to_csv(csv_b, index=False)

    # Confirm fixture really has 11 legacy columns (no quality_flags)
    assert len(pd.read_csv(csv_a).columns) == 11
    assert "quality_flags" not in pd.read_csv(csv_a).columns

    df_a = ck.load_annotator_csv(csv_a)
    df_b = ck.load_annotator_csv(csv_b)
    assert "quality_flags" in df_a.columns
    assert (df_a["quality_flags"] == "").all()

    report = ck.evaluate_dual_annotations(df_a, df_b, split="test")
    assert report.overall.n_evaluated == 4
    assert report.overall.n_disagree == 1
    assert report.n_flagged_a == 0
    assert report.n_flagged_b == 0
    assert report.n_flagged_union == 0
    for flag in ck.VALID_QUALITY_FLAGS:
        assert report.flag_summary[flag] == {
            "annotator_a": 0,
            "annotator_b": 0,
            "union": 0,
        }

    # CLI run preserves quality_flags_a / quality_flags_b as empty strings
    rc = ck.main(
        [
            "--annotator-a",
            str(csv_a),
            "--annotator-b",
            str(csv_b),
            "--split",
            "test",
            "--out-disagreements",
            str(out_dis),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Quality & Boundary Flags Summary" in stdout

    dis_df = pd.read_csv(out_dis, keep_default_na=False)
    assert list(dis_df.columns) == list(ck.DISAGREEMENT_COLUMNS)
    assert list(dis_df["pair_id"]) == ["p2"]
    assert dis_df.iloc[0]["quality_flags_a"] == ""
    assert dis_df.iloc[0]["quality_flags_b"] == ""


def test_compute_kappa_12_column_quality_flags_and_flag_summary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Mix of target-class disagreements, agreements, and Flag & Discard rows
    rows_a = [
        _make_label_row(
            "tr1",
            "chennai_1",
            "train",
            "construction",
            "annotator_a",
            quality_flags="not_a_waterbody",  # excluded when split='test'
        ),
        _make_label_row(
            "te1",
            "guntur_1",
            "test",
            "seasonal",
            "annotator_a",
            quality_flags="borderline_mud_vs_fill;incorrect_boundary",
            notes="muddy edge + shifted polygon",
        ),
        _make_label_row(
            "te2",
            "guntur_1",
            "test",
            "no_change",
            "annotator_a",
            quality_flags="pre_existing_buildings",
        ),
        _make_label_row(
            "te3",
            "guntur_2",
            "test",
            "weeds",
            "annotator_a",
            quality_flags="",
        ),
        _make_label_row(
            "te4",
            "guntur_2",
            "test",
            "construction",
            "annotator_a",
            quality_flags="incomplete_waterbody_coverage",
        ),
        _make_label_row(
            "te5",
            "guntur_2",
            "test",
            "discard",
            "annotator_a",
            quality_flags="cloudy_or_artifact;incorrect_boundary",
            notes="Flag & Discard",
        ),
    ]
    rows_b = [
        _make_label_row(
            "tr1",
            "chennai_1",
            "train",
            "construction",
            "annotator_b",
            quality_flags="not_a_waterbody",
        ),
        _make_label_row(
            "te1",
            "guntur_1",
            "test",
            "construction",
            "annotator_b",
            quality_flags="borderline_mud_vs_fill",
            notes="looks like raised fill",
        ),
        _make_label_row(
            "te2",
            "guntur_1",
            "test",
            "no_change",
            "annotator_b",
            quality_flags="pre_existing_buildings",
        ),
        _make_label_row(
            "te3",
            "guntur_2",
            "test",
            "weeds",
            "annotator_b",
            quality_flags="incomplete_waterbody_coverage",
        ),
        _make_label_row(
            "te4",
            "guntur_2",
            "test",
            "construction",
            "annotator_b",
            quality_flags="",
        ),
        _make_label_row(
            "te5",
            "guntur_2",
            "test",
            "discard",
            "annotator_b",
            quality_flags="incorrect_boundary",
            notes="Flag & Discard",
        ),
    ]

    csv_a = tmp_path / "full_annotator_a.csv"
    csv_b = tmp_path / "full_annotator_b.csv"
    out_dis = tmp_path / "disagreements.csv"
    pd.DataFrame(rows_a).to_csv(csv_a, index=False)
    pd.DataFrame(rows_b).to_csv(csv_b, index=False)

    assert len(pd.read_csv(csv_a).columns) == 12

    report = ck.evaluate_dual_annotations(
        ck.load_annotator_csv(csv_a),
        ck.load_annotator_csv(csv_b),
        split="test",
    )

    # 4 target-class pairs evaluated (te5 excluded as both-discard), 1 disagreement (te1)
    assert report.overall.n_evaluated == 4
    assert report.overall.n_disagree == 1
    assert report.n_excluded_both_discard == 1

    # Flag summary counts ALL 5 common test pairs (including te5 Flag & Discard, excluding tr1)
    assert report.flag_summary == {
        "incorrect_boundary": {"annotator_a": 2, "annotator_b": 1, "union": 2},
        "incomplete_waterbody_coverage": {"annotator_a": 1, "annotator_b": 1, "union": 2},
        "not_a_waterbody": {"annotator_a": 0, "annotator_b": 0, "union": 0},
        "pre_existing_buildings": {"annotator_a": 1, "annotator_b": 1, "union": 1},
        "cloudy_or_artifact": {"annotator_a": 1, "annotator_b": 0, "union": 1},
        "borderline_mud_vs_fill": {"annotator_a": 1, "annotator_b": 1, "union": 1},
    }
    assert report.n_flagged_a == 4  # te1, te2, te4, te5
    assert report.n_flagged_b == 4  # te1, te2, te3, te5
    assert report.n_flagged_union == 5  # te1..te5

    # Verify disagreements.csv carries quality_flags_a and quality_flags_b
    rc = ck.main(
        [
            "--annotator-a",
            str(csv_a),
            "--annotator-b",
            str(csv_b),
            "--split",
            "test",
            "--out-disagreements",
            str(out_dis),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Quality & Boundary Flags Summary (common pairs, n=5)" in stdout
    assert "incorrect_boundary" in stdout
    assert "Flagged patches (>= 1 flag): A=4, B=4, Union=5" in stdout

    dis_df = pd.read_csv(out_dis, keep_default_na=False)
    assert list(dis_df["pair_id"]) == ["te1"]
    assert dis_df.iloc[0]["quality_flags_a"] == "borderline_mud_vs_fill;incorrect_boundary"
    assert dis_df.iloc[0]["quality_flags_b"] == "borderline_mud_vs_fill"
    assert dis_df.iloc[0]["notes_a"] == "muddy edge + shifted polygon"
    assert dis_df.iloc[0]["notes_b"] == "looks like raised fill"


def test_compute_kappa_mixed_legacy_and_12_column_csvs(tmp_path: Path) -> None:
    """One annotator has a legacy 11-col CSV while the other has the upgraded 12-col CSV."""
    rows_a = [
        _make_label_row(
            "p1", "lake_1", "test", "seasonal", "annotator_a", include_flags_col=False
        ),
        _make_label_row(
            "p2", "lake_1", "test", "weeds", "annotator_a", include_flags_col=False
        ),
    ]
    rows_b = [
        _make_label_row(
            "p1",
            "lake_1",
            "test",
            "construction",
            "annotator_b",
            quality_flags="borderline_mud_vs_fill",
        ),
        _make_label_row(
            "p2",
            "lake_1",
            "test",
            "weeds",
            "annotator_b",
            quality_flags="",
        ),
    ]
    csv_a = tmp_path / "a.csv"
    csv_b = tmp_path / "b.csv"
    pd.DataFrame(rows_a).to_csv(csv_a, index=False)
    pd.DataFrame(rows_b).to_csv(csv_b, index=False)

    report = ck.evaluate_dual_annotations(
        ck.load_annotator_csv(csv_a),
        ck.load_annotator_csv(csv_b),
    )
    assert report.flag_summary["borderline_mud_vs_fill"] == {
        "annotator_a": 0,
        "annotator_b": 1,
        "union": 1,
    }
    assert report.disagreements.iloc[0]["quality_flags_a"] == ""
    assert report.disagreements.iloc[0]["quality_flags_b"] == "borderline_mud_vs_fill"


# ---------------------------------------------------------------------------
# 3. export_flagged_issues.py: single/dual merge, lake summary, actions, CLI
# ---------------------------------------------------------------------------


def test_recommend_lake_action_priority() -> None:
    assert (
        efi.recommend_lake_action(
            {"incorrect_boundary": 1, "not_a_waterbody": 3, "borderline_mud_vs_fill": 2}
        )
        == "recheck_lake_boundary"
    )
    assert (
        efi.recommend_lake_action({"incomplete_waterbody_coverage": 2})
        == "recheck_lake_boundary"
    )
    assert (
        efi.recommend_lake_action(
            {"not_a_waterbody": 1, "borderline_mud_vs_fill": 4}
        )
        == "review_lake_exclusion"
    )
    assert (
        efi.recommend_lake_action(
            {"borderline_mud_vs_fill": 1, "cloudy_or_artifact": 2}
        )
        == "joint_adjudication"
    )
    assert (
        efi.recommend_lake_action({"cloudy_or_artifact": 2, "pre_existing_buildings": 1})
        == "review_imagery_quality"
    )
    assert (
        efi.recommend_lake_action({"pre_existing_buildings": 1})
        == "verify_rubric_no_change"
    )
    assert efi.recommend_lake_action({}) == "review_flagged_patches"


def test_export_flagged_issues_single_annotator(tmp_path: Path) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()

    rows_a = [
        _make_label_row(
            "p1",
            "chennai_lake_a",
            "train",
            "discard",
            "annotator_a",
            quality_flags="incorrect_boundary",
            notes="polygon misses north cove",
        ),
        _make_label_row(
            "p2",
            "chennai_lake_a",
            "train",
            "no_change",
            "annotator_a",
            quality_flags="",
        ),
        _make_label_row(
            "p3",
            "chennai_lake_b",
            "train",
            "seasonal",
            "annotator_a",
            quality_flags="borderline_mud_vs_fill",
            notes="hard to tell dry bed vs fill",
        ),
    ]
    csv_a = labels_dir / "pilot_annotator_a.csv"
    pd.DataFrame(rows_a).to_csv(csv_a, index=False)

    discovered = efi.discover_label_csvs(labels_dir, run="pilot")
    assert discovered == [csv_a]

    report = efi.build_flagged_issues_report(discovered)
    assert report.total_rows_read == 3
    assert report.total_unique_patches == 3
    assert len(report.flagged_patches) == 2
    assert list(report.flagged_patches.columns) == list(efi.FLAGGED_PATCH_COLUMNS)
    assert list(report.flagged_lakes_summary.columns) == list(efi.FLAGGED_LAKE_COLUMNS)

    # Lake A (boundary issue) must rank before Lake B (borderline mud vs fill)
    lakes = report.flagged_lakes_summary
    assert list(lakes["lake_id"]) == ["chennai_lake_a", "chennai_lake_b"]
    assert lakes.iloc[0]["recommended_action"] == "recheck_lake_boundary"
    assert lakes.iloc[0]["incorrect_boundary_count"] == 1
    assert lakes.iloc[0]["flagged_patch_count"] == 1
    assert lakes.iloc[1]["recommended_action"] == "joint_adjudication"
    assert lakes.iloc[1]["borderline_mud_vs_fill_count"] == 1


def test_export_flagged_issues_dual_annotator_merge_and_sorting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labels_dir = tmp_path / "labels"
    out_dir = tmp_path / "reports"
    labels_dir.mkdir()

    # Lake severity ladder:
    # 1. lake_boundary_high: 2 boundary/coverage issues (p1 has BOTH incorrect_boundary & incomplete_waterbody_coverage; p2 has incomplete_waterbody_coverage) -> total 3 boundary/coverage flag counts!
    # 2. lake_boundary_low: 1 incorrect_boundary (p3)
    # 3. lake_not_water: 1 not_a_waterbody (p4) -> review_lake_exclusion
    # 4. lake_borderline: 2 borderline_mud_vs_fill (p5, p6) -> joint_adjudication
    # 5. lake_cloudy: 1 cloudy_or_artifact (p7) -> review_imagery_quality
    # 6. lake_preexisting: 1 pre_existing_buildings (p8) -> verify_rubric_no_change
    rows_a = [
        _make_label_row(
            "p1",
            "lake_boundary_high",
            "test",
            "discard",
            "annotator_a",
            quality_flags="incorrect_boundary",
            notes="shifted east",
        ),
        _make_label_row(
            "p2",
            "lake_boundary_high",
            "test",
            "discard",
            "annotator_a",
            quality_flags="incomplete_waterbody_coverage",
            notes="south arm cut off",
        ),
        _make_label_row(
            "p3",
            "lake_boundary_low",
            "train",
            "discard",
            "annotator_a",
            quality_flags="incorrect_boundary",
        ),
        _make_label_row(
            "p4",
            "lake_not_water",
            "train",
            "discard",
            "annotator_a",
            quality_flags="not_a_waterbody",
            notes="fishpond",
        ),
        _make_label_row(
            "p5",
            "lake_borderline",
            "test",
            "seasonal",
            "annotator_a",
            quality_flags="borderline_mud_vs_fill",
        ),
        _make_label_row(
            "p6",
            "lake_borderline",
            "test",
            "construction",
            "annotator_a",
            quality_flags="",  # only B flags p6
        ),
        _make_label_row(
            "p7",
            "lake_cloudy",
            "train",
            "discard",
            "annotator_a",
            quality_flags="cloudy_or_artifact",
        ),
        _make_label_row(
            "p8",
            "lake_preexisting",
            "train",
            "no_change",
            "annotator_a",
            quality_flags="pre_existing_buildings",
        ),
        _make_label_row(
            "p9_clean",
            "lake_clean",
            "train",
            "no_change",
            "annotator_a",
            quality_flags="",
        ),
    ]
    rows_b = [
        # B adds a second distinct flag AND repeats incorrect_boundary on p1
        _make_label_row(
            "p1",
            "lake_boundary_high",
            "test",
            "seasonal",
            "annotator_b",
            quality_flags="incomplete_waterbody_coverage;incorrect_boundary",
            notes="missing west wing too",
        ),
        _make_label_row(
            "p5",
            "lake_borderline",
            "test",
            "construction",
            "annotator_b",
            quality_flags="borderline_mud_vs_fill",
            notes="looks raised",
        ),
        _make_label_row(
            "p6",
            "lake_borderline",
            "test",
            "seasonal",
            "annotator_b",
            quality_flags="borderline_mud_vs_fill",
        ),
        _make_label_row(
            "p9_clean",
            "lake_clean",
            "train",
            "no_change",
            "annotator_b",
            quality_flags="",
        ),
    ]

    # Also drop a non-annotator CSV (disagreements) and another run CSV to verify filtering
    pd.DataFrame(rows_a).to_csv(labels_dir / "full_annotator_a.csv", index=False)
    pd.DataFrame(rows_b).to_csv(labels_dir / "full_annotator_b.csv", index=False)
    pd.DataFrame(rows_a[:1]).to_csv(labels_dir / "pilot_annotator_a.csv", index=False)
    pd.DataFrame({"pair_id": ["x"]}).to_csv(
        labels_dir / "test_disagreements.csv", index=False
    )

    rc = efi.main(
        [
            "--labels-dir",
            str(labels_dir),
            "--run",
            "full",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "Flagged Boundary & Quality Issues Audit Report" in stdout
    assert "full_annotator_a.csv, full_annotator_b.csv" in stdout
    assert "pilot_annotator_a.csv" not in stdout
    assert "test_disagreements.csv" not in stdout

    patches_csv = out_dir / "flagged_patches.csv"
    lakes_csv = out_dir / "flagged_lakes_summary.csv"
    assert patches_csv.is_file()
    assert lakes_csv.is_file()

    patches_df = pd.read_csv(patches_csv, keep_default_na=False)
    lakes_df = pd.read_csv(lakes_csv, keep_default_na=False)

    assert list(patches_df.columns) == list(efi.FLAGGED_PATCH_COLUMNS)
    assert list(lakes_df.columns) == list(efi.FLAGGED_LAKE_COLUMNS)

    # 8 flagged unique patches (p9_clean excluded)
    assert len(patches_df) == 8
    assert "p9_clean" not in set(patches_df["pair_id"])

    # p1 merged cleanly from both annotators with 2 unique flags (sorted first by flag_count desc)
    p1 = patches_df.loc[patches_df["pair_id"] == "p1"].iloc[0]
    assert p1["annotators"] == "annotator_a;annotator_b"
    assert p1["human_labels"] == "annotator_a:discard;annotator_b:seasonal"
    assert p1["quality_flags"] == "incomplete_waterbody_coverage;incorrect_boundary"
    assert p1["notes"] == "annotator_a: shifted east | annotator_b: missing west wing too"
    assert int(p1["flag_count"]) == 2
    assert patches_df.iloc[0]["pair_id"] == "p1"

    # p6 was flagged only by annotator_b
    p6 = patches_df.loc[patches_df["pair_id"] == "p6"].iloc[0]
    assert p6["annotators"] == "annotator_b"
    assert p6["human_labels"] == "annotator_b:seasonal"
    assert int(p6["flag_count"]) == 1

    # Per-lake severity order and exact aggregated counts
    assert list(lakes_df["lake_id"]) == [
        "lake_boundary_high",
        "lake_boundary_low",
        "lake_not_water",
        "lake_borderline",
        "lake_cloudy",
        "lake_preexisting",
    ]
    assert list(lakes_df["recommended_action"]) == [
        "recheck_lake_boundary",
        "recheck_lake_boundary",
        "review_lake_exclusion",
        "joint_adjudication",
        "review_imagery_quality",
        "verify_rubric_no_change",
    ]

    high = lakes_df.iloc[0]
    assert int(high["flagged_patch_count"]) == 2
    assert int(high["incorrect_boundary_count"]) == 1  # p1 counted once despite dual-flag
    assert int(high["incomplete_waterbody_coverage_count"]) == 2  # p1 + p2
    assert int(high["not_a_waterbody_count"]) == 0

    borderline = lakes_df.loc[lakes_df["lake_id"] == "lake_borderline"].iloc[0]
    assert int(borderline["flagged_patch_count"]) == 2
    assert int(borderline["borderline_mud_vs_fill_count"]) == 2


def test_export_flagged_issues_legacy_csv_without_quality_flags(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    legacy_rows = [
        _make_label_row(
            "p1", "lake_1", "train", "no_change", "annotator_a", include_flags_col=False
        ),
        _make_label_row(
            "p2", "lake_1", "train", "weeds", "annotator_a", include_flags_col=False
        ),
    ]
    legacy_csv = labels_dir / "full_annotator_a.csv"
    pd.DataFrame(legacy_rows).to_csv(legacy_csv, index=False)

    rc = efi.main(["--label-files", str(legacy_csv), "--out-dir", str(tmp_path / "out")])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "No quality or boundary flags recorded" in stdout

    patches_df = pd.read_csv(tmp_path / "out" / "flagged_patches.csv", keep_default_na=False)
    lakes_df = pd.read_csv(
        tmp_path / "out" / "flagged_lakes_summary.csv", keep_default_na=False
    )
    assert len(patches_df) == 0
    assert list(patches_df.columns) == list(efi.FLAGGED_PATCH_COLUMNS)
    assert len(lakes_df) == 0
    assert list(lakes_df.columns) == list(efi.FLAGGED_LAKE_COLUMNS)


def test_export_flagged_issues_empty_directory_graceful_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty_dir = tmp_path / "empty_labels"
    empty_dir.mkdir()
    (empty_dir / ".gitkeep").write_text("", encoding="utf-8")

    rc = efi.main(["--labels-dir", str(empty_dir)])
    assert rc == 0
    stdout = capsys.readouterr().out
    assert "No labelled CSV files found" in stdout
    # Must NOT create issue_reports directory when no label CSVs exist
    assert not (empty_dir / "issue_reports").exists()

    # Non-existent directory also exits 0 cleanly
    missing_dir = tmp_path / "does_not_exist"
    rc2 = efi.main(["--labels-dir", str(missing_dir), "--run", "full"])
    assert rc2 == 0
    stdout2 = capsys.readouterr().out
    assert "No labelled CSV files found" in stdout2


def test_export_flagged_issues_explicit_label_files_and_split_filter(
    tmp_path: Path,
) -> None:
    csv_a = tmp_path / "custom_a.csv"
    rows = [
        _make_label_row(
            "tr1",
            "chennai_1",
            "train",
            "discard",
            "annotator_a",
            quality_flags="incorrect_boundary",
        ),
        _make_label_row(
            "te1",
            "guntur_1",
            "test",
            "discard",
            "annotator_a",
            quality_flags="not_a_waterbody",
        ),
    ]
    pd.DataFrame(rows).to_csv(csv_a, index=False)

    out_dir = tmp_path / "out_test_only"
    rc = efi.main(
        [
            "--label-files",
            str(csv_a),
            "--split",
            "test",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    patches_df = pd.read_csv(out_dir / "flagged_patches.csv", keep_default_na=False)
    lakes_df = pd.read_csv(out_dir / "flagged_lakes_summary.csv", keep_default_na=False)
    assert list(patches_df["pair_id"]) == ["te1"]
    assert list(lakes_df["lake_id"]) == ["guntur_1"]
    assert lakes_df.iloc[0]["recommended_action"] == "review_lake_exclusion"


def test_export_flagged_issues_cli_subprocess_and_default_out_dir(
    tmp_path: Path,
) -> None:
    labels_dir = tmp_path / "labels"
    labels_dir.mkdir()
    rows = [
        _make_label_row(
            "p1",
            "guntur_krosuru_cheruvu",
            "test",
            "discard",
            "annotator_a",
            quality_flags="incomplete_waterbody_coverage;incorrect_boundary",
            notes="missing south inlet",
        ),
        _make_label_row(
            "p2",
            "guntur_krosuru_cheruvu",
            "test",
            "no_change",
            "annotator_a",
            quality_flags="",
        ),
    ]
    pd.DataFrame(rows).to_csv(labels_dir / "full_annotator_a.csv", index=False)

    # Invoke via `python -m src.data.export_flagged_issues` without --out-dir
    # so default out-dir resolves cleanly under <labels-dir>/issue_reports
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.data.export_flagged_issues",
            "--labels-dir",
            str(labels_dir),
            "--run",
            "full",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "Flagged Boundary & Quality Issues Audit Report" in proc.stdout
    assert "recheck_lake_boundary" in proc.stdout

    default_out = labels_dir / "issue_reports"
    assert (default_out / "flagged_patches.csv").is_file()
    assert (default_out / "flagged_lakes_summary.csv").is_file()


def test_export_flagged_issues_header_only_csv_and_metadata_mismatch(
    tmp_path: Path,
) -> None:
    # Header-only CSV (0 rows) is handled cleanly
    header_only = tmp_path / "full_annotator_a.csv"
    pd.DataFrame(columns=list(ck.LABEL_COLUMNS)).to_csv(header_only, index=False)
    report = efi.build_flagged_issues_report([header_only])
    assert report.total_rows_read == 0
    assert report.flagged_patches.empty
    assert report.flagged_lakes_summary.empty

    # Conflicting lake_id across annotators for same pair_id raises ValueError
    csv_a = tmp_path / "bad_annotator_a.csv"
    csv_b = tmp_path / "bad_annotator_b.csv"
    pd.DataFrame(
        [
            _make_label_row(
                "p1",
                "lake_a",
                "test",
                "discard",
                "annotator_a",
                quality_flags="incorrect_boundary",
            )
        ]
    ).to_csv(csv_a, index=False)
    pd.DataFrame(
        [
            _make_label_row(
                "p1",
                "lake_b",
                "test",
                "discard",
                "annotator_b",
                quality_flags="incorrect_boundary",
            )
        ]
    ).to_csv(csv_b, index=False)
    with pytest.raises(ValueError, match="Metadata mismatch"):
        efi.build_flagged_issues_report([csv_a, csv_b])


def test_flagged_issues_modules_respect_spec_guardrails() -> None:
    for rel_path in (
        "src/data/compute_kappa.py",
        "src/data/export_flagged_issues.py",
    ):
        text = Path(rel_path).read_text(encoding="utf-8")
        assert '"COPERNICUS/S2"' not in text
        assert "'COPERNICUS/S2'" not in text
        assert "QA60" not in text
        assert "ee.Authenticate" not in text
