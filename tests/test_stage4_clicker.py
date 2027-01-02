"""Unit and smoke tests for Stage 4 Human Verification Clicker and Cohen's Kappa."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from app import verify_patches as vp
from src.data import compute_kappa as ck

PILOT_CANDIDATES_CSV = Path("data/patches/pilot/candidates.csv")
FULL_CANDIDATES_CSV = Path("data/patches/full/candidates.csv")
APP_SCRIPT = Path(__file__).resolve().parent.parent / "app" / "verify_patches.py"


def _make_preview_png(path: Path, color: tuple[int, int, int] = (40, 120, 180)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (256, 64), color=color)
    img.save(path, format="PNG")
    return path


def _make_png_bytes(
    size: tuple[int, int] = (320, 120),
    color: tuple[int, int, int] = (30, 90, 150),
) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_candidates_fixture(
    root: Path,
    run_name: str = "pilot",
) -> tuple[Path, Path, pd.DataFrame]:
    """Create a synthetic data/patches/<run>/candidates.csv fixture with PNG previews."""
    run_dir = root / "patches" / run_name
    previews_dir = run_dir / "previews"
    arrays_dir = run_dir / "arrays"
    previews_dir.mkdir(parents=True, exist_ok=True)
    arrays_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = [
        {
            "pair_id": "chennai_ambattur_lake_2019_2021_2023_r0_c0",
            "lake_id": "chennai_ambattur_lake",
            "lake_name": "Ambattur Lake",
            "region": "chennai",
            "split": "train",
            "t1_year": 2019,
            "t2_year": 2021,
            "t3_year": 2023,
            "row_px": 0,
            "col_px": 0,
            "center_lat": 13.1150,
            "center_lon": 80.1450,
            "lake_overlap_frac": 0.62,
            "auto_class": "construction",
            "auto_score": 0.91,
            "ndwi_loss_frac": 0.48,
            "ndvi_gain_frac": 0.05,
            "ob_gain_frac": 0.22,
            "dw_built_gain_frac": 0.19,
            "dw_veg_gain_frac": 0.04,
            "dw_bare_t2_water_t3_frac": 0.01,
            "array_path": str((arrays_dir / "p1.npz").as_posix()),
            "preview_path": str(
                _make_preview_png(previews_dir / "p1.png", (180, 60, 60)).as_posix()
            ),
            "google_earth_url": "https://earth.google.com/web/@13.115000,80.145000,400a,1200d,35y,0h,0t,0r",
        },
        {
            "pair_id": "chennai_velachery_lake_2019_2021_2023_r64_c0",
            "lake_id": "chennai_velachery_lake",
            "lake_name": "Velachery Lake",
            "region": "chennai",
            "split": "train",
            "t1_year": 2019,
            "t2_year": 2021,
            "t3_year": 2023,
            "row_px": 64,
            "col_px": 0,
            "center_lat": 12.9850,
            "center_lon": 80.2200,
            "lake_overlap_frac": 0.78,
            "auto_class": "weeds",
            "auto_score": 0.67,
            "ndwi_loss_frac": 0.35,
            "ndvi_gain_frac": 0.44,
            "ob_gain_frac": 0.00,
            "dw_built_gain_frac": 0.00,
            "dw_veg_gain_frac": 0.41,
            "dw_bare_t2_water_t3_frac": 0.02,
            "array_path": str((arrays_dir / "p2.npz").as_posix()),
            "preview_path": str(
                _make_preview_png(previews_dir / "p2.png", (50, 170, 70)).as_posix()
            ),
            "google_earth_url": "https://earth.google.com/web/@12.985000,80.220000,400a,1200d,35y,0h,0t,0r",
        },
        {
            "pair_id": "guntur_lakaram_lake_2019_2021_2023_r0_c64",
            "lake_id": "guntur_lakaram_lake",
            "lake_name": "Lakaram Lake (Khammam)",
            "region": "guntur_200km",
            "split": "test",
            "t1_year": 2019,
            "t2_year": 2021,
            "t3_year": 2023,
            "row_px": 0,
            "col_px": 64,
            "center_lat": 17.2580,
            "center_lon": 80.1570,
            "lake_overlap_frac": 0.54,
            "auto_class": "seasonal",
            "auto_score": 0.82,
            "ndwi_loss_frac": 0.31,
            "ndvi_gain_frac": 0.03,
            "ob_gain_frac": 0.01,
            "dw_built_gain_frac": 0.00,
            "dw_veg_gain_frac": 0.02,
            "dw_bare_t2_water_t3_frac": 0.29,
            "array_path": str((arrays_dir / "p3.npz").as_posix()),
            "preview_path": str(
                _make_preview_png(previews_dir / "p3.png", (180, 150, 90)).as_posix()
            ),
            "google_earth_url": "https://earth.google.com/web/@17.258000,80.157000,400a,1200d,35y,0h,0t,0r",
        },
    ]
    df = pd.DataFrame(rows, columns=list(vp.CANDIDATE_REQUIRED_COLUMNS))
    csv_path = run_dir / "candidates.csv"
    df.to_csv(csv_path, index=False)
    labels_dir = root / "labels"
    return root / "patches", labels_dir, df


# ---------------------------------------------------------------------------
# 1. Pure clicker helpers: atomic upsert, resume/filtering, blind separation
# ---------------------------------------------------------------------------


def test_atomic_upsert_and_resume_filtering(tmp_path: Path) -> None:
    patches_dir, labels_dir, df = _make_synthetic_candidates_fixture(tmp_path)
    assert vp.discover_available_runs(patches_dir) == ["pilot"]

    label_a = vp.get_label_csv_path("pilot", "annotator_a", labels_dir)
    assert label_a == labels_dir / "pilot_annotator_a.csv"

    # Initial upsert creates CSV with exact schema and leaves zero temp files
    updated = vp.upsert_label(
        label_path=label_a,
        candidate_row=df.iloc[0].to_dict(),
        human_label="construction",
        annotator="annotator_a",
        notes="Visible roofs in GE 2022",
        timestamp_utc="2026-01-15T10:00:00Z",
    )
    assert list(updated.columns) == list(vp.LABEL_COLUMNS)
    assert len(updated) == 1
    assert list(labels_dir.glob("*.tmp")) == []

    # Upsert second patch preserves first row
    updated = vp.upsert_label(
        label_path=label_a,
        candidate_row=df.iloc[1].to_dict(),
        human_label="weeds",
        annotator="annotator_a",
        notes="Hyacinth mat",
        timestamp_utc="2026-01-15T10:05:00Z",
    )
    assert len(updated) == 2

    # Upsert existing pair_id updates in place without duplicates
    updated = vp.upsert_label(
        label_path=label_a,
        candidate_row=df.iloc[0].to_dict(),
        human_label="seasonal",
        annotator="annotator_a",
        notes="Updated after checking 2023 refill",
        timestamp_utc="2026-01-15T10:10:00Z",
    )
    assert len(updated) == 2
    reloaded = vp.load_labels(label_a)
    assert len(reloaded) == 2
    row0 = reloaded.loc[reloaded["pair_id"] == df.iloc[0]["pair_id"]].iloc[0]
    assert row0["human_label"] == "seasonal"
    assert row0["notes"] == "Updated after checking 2023 refill"
    assert row0["timestamp_utc"] == "2026-01-15T10:10:00Z"

    # Resume / unlabelled filtering hides labelled pair_ids and sorts by auto_score desc
    unlabelled = vp.filter_candidates(df, reloaded, unlabelled_only=True)
    assert list(unlabelled["pair_id"]) == [df.iloc[2]["pair_id"]]

    # Unlabelled_only=False returns all 3 sorted by auto_score desc: 0.91, 0.82, 0.67
    all_sorted = vp.filter_candidates(df, reloaded, unlabelled_only=False)
    assert list(all_sorted["pair_id"]) == [
        df.iloc[0]["pair_id"],
        df.iloc[2]["pair_id"],
        df.iloc[1]["pair_id"],
    ]

    # Split, lake_id, and auto_class filters
    test_only = vp.filter_candidates(df, reloaded, unlabelled_only=False, split="test")
    assert list(test_only["lake_id"]) == ["guntur_lakaram_lake"]
    weeds_only = vp.filter_candidates(
        df, reloaded, unlabelled_only=False, auto_class="weeds"
    )
    assert list(weeds_only["lake_id"]) == ["chennai_velachery_lake"]

    # Summary counts
    summary = vp.compute_label_summary(df, reloaded)
    assert summary["total_candidates"] == 3
    assert summary["labelled_count"] == 2
    assert summary["unlabelled_count"] == 1
    assert summary["progress_frac"] == pytest.approx(2.0 / 3.0)
    assert summary["class_counts"] == {
        "no_change": 0,
        "seasonal": 1,
        "weeds": 1,
        "construction": 0,
        "discard": 0,
    }


def test_blind_dual_annotation_separation(tmp_path: Path) -> None:
    _, labels_dir, df = _make_synthetic_candidates_fixture(tmp_path)
    test_row = df.loc[df["split"] == "test"].iloc[0].to_dict()

    path_a = vp.get_label_csv_path("pilot", "annotator_a", labels_dir)
    path_b = vp.get_label_csv_path("pilot", "annotator_b", labels_dir)
    assert path_a != path_b

    # Annotator A labels the held-out test patch
    vp.upsert_label(
        label_path=path_a,
        candidate_row=test_row,
        human_label="construction",
        annotator="annotator_a",
        notes="SECRET_A_NOTE",
    )

    # Annotator B's file must remain completely untouched and blind
    assert not path_b.exists()
    labels_b = vp.load_labels(path_b)
    assert labels_b.empty

    unlabelled_for_b = vp.filter_candidates(
        df, labels_b, unlabelled_only=True, split="test"
    )
    assert list(unlabelled_for_b["pair_id"]) == [test_row["pair_id"]]

    # Annotator B independently saves a different label; Annotator A's CSV is unchanged
    vp.upsert_label(
        label_path=path_b,
        candidate_row=test_row,
        human_label="seasonal",
        annotator="annotator_b",
        notes="INDEPENDENT_B_NOTE",
    )
    reloaded_a = vp.load_labels(path_a)
    reloaded_b = vp.load_labels(path_b)
    assert reloaded_a.iloc[0]["human_label"] == "construction"
    assert reloaded_a.iloc[0]["notes"] == "SECRET_A_NOTE"
    assert reloaded_b.iloc[0]["human_label"] == "seasonal"
    assert reloaded_b.iloc[0]["notes"] == "INDEPENDENT_B_NOTE"


def test_validation_guards(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        vp.validate_candidates_df(pd.DataFrame({"pair_id": ["x"]}))

    with pytest.raises(ValueError, match="Invalid annotator"):
        vp.get_label_csv_path("pilot", "annotator_c", tmp_path)

    _, labels_dir, df = _make_synthetic_candidates_fixture(tmp_path)
    label_a = vp.get_label_csv_path("pilot", "annotator_a", labels_dir)
    with pytest.raises(ValueError, match="Invalid human_label"):
        vp.upsert_label(label_a, df.iloc[0].to_dict(), "encroached", "annotator_a")


# ---------------------------------------------------------------------------
# 2. Cohen's Kappa mathematical accuracy & adjudication CSV tests
# ---------------------------------------------------------------------------


def test_kappa_perfect_agreement_and_pe_one_edge_case() -> None:
    labels = ["no_change", "seasonal", "weeds", "construction"] * 3
    res = ck.compute_cohens_kappa(labels, labels)
    assert res.observed_agreement == pytest.approx(1.0)
    assert res.expected_agreement == pytest.approx(0.25)
    assert res.kappa == pytest.approx(1.0)
    assert res.passes_target is True

    # Edge case: both annotators pick the exact same single class -> p_e == 1.0
    const_labels = ["no_change"] * 8
    edge = ck.compute_cohens_kappa(const_labels, const_labels)
    assert edge.observed_agreement == pytest.approx(1.0)
    assert edge.expected_agreement == pytest.approx(1.0)
    assert edge.kappa == pytest.approx(1.0)
    assert edge.passes_target is True


def test_kappa_chance_agreement_is_zero() -> None:
    a = ["no_change", "no_change", "construction", "construction"]
    b = ["no_change", "construction", "no_change", "construction"]
    res = ck.compute_cohens_kappa(a, b)
    assert res.observed_agreement == pytest.approx(0.5)
    assert res.expected_agreement == pytest.approx(0.5)
    assert res.kappa == pytest.approx(0.0)
    assert res.passes_target is False


def test_kappa_textbook_confusion_matrices() -> None:
    # Classic 2x2 textbook matrix: [[20, 5], [10, 15]], N=50 -> p_o=0.70, p_e=0.50, kappa=0.40
    a_2 = ["no_change"] * 25 + ["construction"] * 25
    b_2 = (
        ["no_change"] * 20
        + ["construction"] * 5
        + ["no_change"] * 10
        + ["construction"] * 15
    )
    res_2 = ck.compute_cohens_kappa(a_2, b_2)
    assert res_2.n_evaluated == 50
    assert res_2.observed_agreement == pytest.approx(0.70)
    assert res_2.expected_agreement == pytest.approx(0.50)
    assert res_2.kappa == pytest.approx(0.40)
    assert res_2.passes_target is False
    assert int(res_2.confusion_matrix.loc["no_change", "no_change"]) == 20
    assert int(res_2.confusion_matrix.loc["no_change", "construction"]) == 5
    assert int(res_2.confusion_matrix.loc["construction", "no_change"]) == 10
    assert int(res_2.confusion_matrix.loc["construction", "construction"]) == 15

    # Known 4-class matrix: N=40, agree=36 -> p_o=0.90, p_e=0.25, kappa=13/15 (~0.8667)
    a_4 = (
        ["no_change"] * 10
        + ["seasonal"] * 10
        + ["weeds"] * 10
        + ["construction"] * 10
    )
    b_4 = (
        ["no_change"] * 9
        + ["seasonal"] * 1
        + ["seasonal"] * 8
        + ["weeds"] * 1
        + ["no_change"] * 1
        + ["weeds"] * 9
        + ["construction"] * 1
        + ["construction"] * 10
    )
    res_4 = ck.compute_cohens_kappa(a_4, b_4)
    assert res_4.n_evaluated == 40
    assert res_4.n_agree == 36
    assert res_4.n_disagree == 4
    assert res_4.observed_agreement == pytest.approx(0.90)
    assert res_4.expected_agreement == pytest.approx(0.25)
    assert res_4.kappa == pytest.approx(13.0 / 15.0)
    assert res_4.passes_target is True


def test_compute_kappa_cli_split_discard_and_disagreements_csv(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def _row(
        pid: str,
        lake: str,
        split: str,
        label: str,
        annotator: str,
        notes: str = "",
    ) -> dict[str, Any]:
        return {
            "pair_id": pid,
            "lake_id": lake,
            "split": split,
            "t1_year": 2019,
            "t2_year": 2021,
            "t3_year": 2023,
            "auto_class": "construction",
            "human_label": label,
            "notes": notes,
            "annotator": annotator,
            "timestamp_utc": "2026-01-15T12:00:00Z",
        }

    # Train row (should be excluded when --split test is passed)
    rows_a = [_row("tr_1", "chennai_1", "train", "construction", "annotator_a")]
    rows_b = [_row("tr_1", "chennai_1", "train", "weeds", "annotator_b")]

    # Test rows across 2 lakes: 8 target pairs (7 agree, 1 disagree) + 1 both-discard + 1 one-discard
    test_pairs = [
        ("te_1", "guntur_a", "no_change", "no_change"),
        ("te_2", "guntur_a", "no_change", "no_change"),
        ("te_3", "guntur_a", "seasonal", "seasonal"),
        ("te_4", "guntur_a", "seasonal", "construction"),  # disagreement
        ("te_5", "guntur_b", "weeds", "weeds"),
        ("te_6", "guntur_b", "weeds", "weeds"),
        ("te_7", "guntur_b", "construction", "construction"),
        ("te_8", "guntur_b", "construction", "construction"),
        ("te_9", "guntur_b", "discard", "discard"),  # both discard
        ("te_10", "guntur_b", "discard", "weeds"),  # single discard conflict
    ]
    for pid, lake, la, lb in test_pairs:
        rows_a.append(_row(pid, lake, "test", la, "annotator_a", notes=f"a:{pid}"))
        rows_b.append(_row(pid, lake, "test", lb, "annotator_b", notes=f"b:{pid}"))

    csv_a = tmp_path / "full_annotator_a.csv"
    csv_b = tmp_path / "full_annotator_b.csv"
    out_disagree = tmp_path / "test_disagreements.csv"
    pd.DataFrame(rows_a).to_csv(csv_a, index=False)
    pd.DataFrame(rows_b).to_csv(csv_b, index=False)

    # Default run: --split test excludes train + both discard rows -> 8 target pairs
    exit_code = ck.main(
        [
            "--annotator-a",
            str(csv_a),
            "--annotator-b",
            str(csv_b),
            "--split",
            "test",
            "--out-disagreements",
            str(out_disagree),
        ]
    )
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "PASS" in stdout
    assert "Excluded discard  : 1 both-discard, 1 single-annotator discard" in stdout

    assert out_disagree.is_file()
    dis_df = pd.read_csv(out_disagree, keep_default_na=False)
    assert list(dis_df["pair_id"]) == ["te_4"]
    assert dis_df.iloc[0]["label_a"] == "seasonal"
    assert dis_df.iloc[0]["label_b"] == "construction"
    assert dis_df.iloc[0]["notes_a"] == "a:te_4"
    assert dis_df.iloc[0]["notes_b"] == "b:te_4"

    # With --include-discard: all 10 test pairs evaluated, 2 disagreements (te_4, te_10)
    out_disagree_inc = tmp_path / "test_disagreements_inc.csv"
    exit_code_inc = ck.main(
        [
            "--annotator-a",
            str(csv_a),
            "--annotator-b",
            str(csv_b),
            "--split",
            "test",
            "--include-discard",
            "--out-disagreements",
            str(out_disagree_inc),
        ]
    )
    assert exit_code_inc == 0
    dis_inc_df = pd.read_csv(out_disagree_inc, keep_default_na=False)
    assert sorted(dis_inc_df["pair_id"].tolist()) == ["te_10", "te_4"]

    # Perfect agreement produces a 0-row disagreements CSV with exact headers
    out_empty = tmp_path / "empty_disagreements.csv"
    exit_code_same = ck.main(
        [
            "--annotator-a",
            str(csv_a),
            "--annotator-b",
            str(csv_a),
            "--split",
            "test",
            "--out-disagreements",
            str(out_empty),
        ]
    )
    assert exit_code_same == 0
    empty_dis_df = pd.read_csv(out_empty, keep_default_na=False)
    assert len(empty_dis_df) == 0
    assert list(empty_dis_df.columns) == list(ck.DISAGREEMENT_COLUMNS)


def test_kappa_worse_than_chance_is_negative() -> None:
    a = ["no_change", "no_change", "construction", "construction"]
    b = ["construction", "construction", "no_change", "no_change"]
    res = ck.compute_cohens_kappa(a, b)
    assert res.observed_agreement == pytest.approx(0.0)
    assert res.expected_agreement == pytest.approx(0.5)
    assert res.kappa == pytest.approx(-1.0)
    assert res.passes_target is False


# ---------------------------------------------------------------------------
# 3. Streamlit AppTest smoke test (synthetic fixture + optional real pilot)
# ---------------------------------------------------------------------------


def test_streamlit_apptest_smoke_and_blind_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patches_dir, labels_dir, df = _make_synthetic_candidates_fixture(tmp_path)
    monkeypatch.setenv("VERIFY_PATCHES_ROOT", str(patches_dir))
    monkeypatch.setenv("VERIFY_LABELS_ROOT", str(labels_dir))
    monkeypatch.setenv("VERIFY_DISABLE_HIGHRES", "1")

    at = AppTest.from_file(APP_SCRIPT, default_timeout=15)
    at.run()
    assert not at.exception

    # Highest auto_score patch is Ambattur Lake (train, 0.91)
    assert any("Ambattur Lake" in h.value for h in at.subheader)

    # Skip -> moves to #2 (Lakaram Lake, 0.82), Previous -> back to #1 (Ambattur Lake)
    at.button(key="nav_skip").click().run()
    assert not at.exception
    assert any("Lakaram Lake" in h.value for h in at.subheader)
    at.button(key="nav_previous").click().run()
    assert not at.exception
    assert any("Ambattur Lake" in h.value for h in at.subheader)

    # Filter to split == "test" as annotator_a and label the Lakaram test patch
    at.sidebar.selectbox(key="verify_split_filter").set_value("test").run()
    assert not at.exception
    assert any("Lakaram Lake" in h.value for h in at.subheader)
    assert any("blind verification mode" in i.value for i in at.info)

    test_pair_id = str(df.loc[df["split"] == "test", "pair_id"].iloc[0])
    at.text_input(key=f"notes_annotator_a_pilot_{test_pair_id}").set_value(
        "BLIND_SECRET_FROM_A"
    )
    at.button(key="label_btn_construction").click().run()
    assert not at.exception

    # Confirm annotator_a CSV was written atomically with exact columns
    path_a = labels_dir / "pilot_annotator_a.csv"
    assert path_a.is_file()
    saved_a = vp.load_labels(path_a)
    assert len(saved_a) == 1
    assert saved_a.iloc[0]["pair_id"] == test_pair_id
    assert saved_a.iloc[0]["human_label"] == "construction"
    assert saved_a.iloc[0]["notes"] == "BLIND_SECRET_FROM_A"

    # Switch to annotator_b on split == "test": must NOT see annotator_a's label or note!
    at.sidebar.selectbox(key="verify_annotator_select").set_value("annotator_b").run()
    assert not at.exception
    assert any("Lakaram Lake" in h.value for h in at.subheader)
    all_rendered_text = " ".join(
        [
            *(m.value for m in at.markdown),
            *(c.value for c in at.caption),
            *(i.value for i in at.info),
            *(s.value for s in at.success),
        ]
    )
    assert "BLIND_SECRET_FROM_A" not in all_rendered_text
    assert not (labels_dir / "pilot_annotator_b.csv").exists()


def test_real_pilot_candidates_smoke_if_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Smoke-check real Stage 3 pilot candidates when available (writes labels only to tmp)."""
    if not PILOT_CANDIDATES_CSV.is_file():
        pytest.skip("data/patches/pilot/candidates.csv not yet generated by miner")

    candidates_df = vp.load_candidates(PILOT_CANDIDATES_CSV)
    assert len(candidates_df) > 0
    for preview_str in candidates_df["preview_path"]:
        resolved = vp.resolve_preview_path(preview_str, PILOT_CANDIDATES_CSV)
        assert resolved.is_file(), f"Missing pilot preview: {preview_str}"

    tmp_labels = tmp_path / "labels"
    monkeypatch.setenv("VERIFY_PATCHES_ROOT", str(Path("data/patches").resolve()))
    monkeypatch.setenv("VERIFY_LABELS_ROOT", str(tmp_labels))
    monkeypatch.setenv("VERIFY_DISABLE_HIGHRES", "1")

    at = AppTest.from_file(APP_SCRIPT, default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.subheader) >= 1

    # Verify filtering to held-out pilot test split & atomic click save into tmp_labels
    at.sidebar.selectbox(key="verify_split_filter").set_value("test").run()
    assert not at.exception
    assert any("blind verification mode" in i.value for i in at.info)

    at.button(key="label_btn_seasonal").click().run()
    assert not at.exception
    saved_pilot_a = vp.load_labels(tmp_labels / "pilot_annotator_a.csv")
    assert len(saved_pilot_a) == 1
    assert saved_pilot_a.iloc[0]["split"] == "test"
    assert saved_pilot_a.iloc[0]["human_label"] == "seasonal"
    assert not (tmp_labels / "pilot_annotator_b.csv").exists()


def test_real_full_candidates_smoke_if_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 2 smoke-check on real data/patches/full/candidates.csv (writes only to tmp)."""
    if not FULL_CANDIDATES_CSV.is_file():
        pytest.skip("data/patches/full/candidates.csv not yet generated by miner")

    patches_root = Path("data/patches").resolve()
    available_runs = vp.discover_available_runs(patches_root)
    assert "full" in available_runs

    candidates_df = vp.load_candidates(FULL_CANDIDATES_CSV)
    assert len(candidates_df) > 0

    # Resolve 100% of preview PNGs on disk
    missing_previews = [
        p
        for p in candidates_df["preview_path"]
        if not vp.resolve_preview_path(p, FULL_CANDIDATES_CSV).is_file()
    ]
    assert missing_previews == [], f"Missing full preview PNGs: {missing_previews[:5]}"

    # Verify strict train/test filtering and 5 held-out Guntur test lakes
    empty_labels = vp.empty_labels_df()
    train_df = vp.filter_candidates(candidates_df, empty_labels, split="train")
    test_df = vp.filter_candidates(candidates_df, empty_labels, split="test")
    assert len(train_df) + len(test_df) == len(candidates_df)
    train_lakes = set(train_df["lake_id"].unique())
    test_lakes = sorted(test_df["lake_id"].unique().tolist())
    assert len(test_lakes) == 5
    assert train_lakes.isdisjoint(test_lakes)
    assert test_df["auto_score"].is_monotonic_decreasing

    # Non-destructive AppTest smoke check selecting 'full' and testing blind mode on all 5 test lakes
    tmp_labels = tmp_path / "labels"
    monkeypatch.setenv("VERIFY_PATCHES_ROOT", str(patches_root))
    monkeypatch.setenv("VERIFY_LABELS_ROOT", str(tmp_labels))
    monkeypatch.setenv("VERIFY_DISABLE_HIGHRES", "1")

    at = AppTest.from_file(APP_SCRIPT, default_timeout=20)
    at.run()
    assert not at.exception

    run_select = at.sidebar.selectbox(key="verify_run_select")
    assert "full" in run_select.options
    run_select.set_value("full").run()
    assert not at.exception

    # Verify train filter works cleanly
    at.sidebar.selectbox(key="verify_split_filter").set_value("train").run()
    assert not at.exception
    assert len(at.subheader) >= 1

    # Switch to test split and verify all 5 Guntur test lakes appear in lake filter
    at.sidebar.selectbox(key="verify_split_filter").set_value("test").run()
    assert not at.exception
    lake_options = at.sidebar.selectbox(key="verify_lake_filter").options
    assert set(test_lakes).issubset(set(lake_options))

    # Annotator A labels 1 patch in each of the 5 Guntur test lakes with a secret note
    secret_notes: list[str] = []
    for lake_id in test_lakes:
        at.sidebar.selectbox(key="verify_lake_filter").set_value(lake_id).run()
        assert not at.exception
        assert any("blind verification mode" in i.value for i in at.info)

        top_pair_id = str(
            test_df.loc[test_df["lake_id"] == lake_id, "pair_id"].iloc[0]
        )
        secret = f"BLIND_A_SECRET_{lake_id}"
        secret_notes.append(secret)
        at.text_input(key=f"notes_annotator_a_full_{top_pair_id}").set_value(secret)
        at.button(key="label_btn_construction").click().run()
        assert not at.exception

    path_a = tmp_labels / "full_annotator_a.csv"
    path_b = tmp_labels / "full_annotator_b.csv"
    assert path_a.is_file()
    assert not path_b.exists()

    saved_a = vp.load_labels(path_a)
    assert len(saved_a) == 5
    assert sorted(saved_a["lake_id"].tolist()) == test_lakes
    assert (saved_a["split"] == "test").all()

    # Switch to annotator_b and confirm blind isolation across all 5 Guntur test lakes
    at.sidebar.selectbox(key="verify_annotator_select").set_value("annotator_b").run()
    assert not at.exception
    for lake_id in test_lakes:
        at.sidebar.selectbox(key="verify_lake_filter").set_value(lake_id).run()
        assert not at.exception
        assert any("blind verification mode" in i.value for i in at.info)
        rendered = " ".join(
            [
                *(m.value for m in at.markdown),
                *(c.value for c in at.caption),
                *(i.value for i in at.info),
                *(s.value for s in at.success),
            ]
        )
        for secret in secret_notes:
            assert secret not in rendered

        # Verify unlabelled queue for annotator_b still includes every patch in this test lake
        expected_lake_count = int((test_df["lake_id"] == lake_id).sum())
        assert any(
            f"#1 of {expected_lake_count}" in str(m.value) for m in at.metric
        )

    assert not path_b.exists()

    # End-to-end interop check: annotator_b labels same 5 test patches -> compute_kappa runs cleanly
    for _, row_a in saved_a.iterrows():
        cand_row = candidates_df.loc[
            candidates_df["pair_id"] == row_a["pair_id"]
        ].iloc[0]
        vp.upsert_label(
            label_path=path_b,
            candidate_row=cand_row.to_dict(),
            human_label="construction",
            annotator="annotator_b",
            notes="independent_b",
        )
    report = ck.evaluate_dual_annotations(
        ck.load_annotator_csv(path_a),
        ck.load_annotator_csv(path_b),
        split="test",
    )
    assert report.overall.n_evaluated == 5
    assert report.overall.kappa == pytest.approx(1.0)
    assert len(report.per_lake) == 5


def test_stage4_code_respects_spec_guardrails() -> None:
    for rel_path in ("app/verify_patches.py", "src/data/compute_kappa.py"):
        text = Path(rel_path).read_text(encoding="utf-8")
        assert '"COPERNICUS/S2"' not in text
        assert "'COPERNICUS/S2'" not in text
        assert "QA60" not in text
        assert "ee.Authenticate" not in text


# ---------------------------------------------------------------------------
# 4. Upgrade tests: structured quality_flags, legacy CSVs, blind flags,
#    High-Res Wayback view-mode switching, False-Color NIR & Flag & Discard
# ---------------------------------------------------------------------------


def test_quality_flags_serialize_parse_and_validation() -> None:
    assert len(vp.LABEL_COLUMNS) == 12
    assert "quality_flags" in vp.LABEL_COLUMNS
    assert vp.VALID_QUALITY_FLAGS == (
        "incorrect_boundary",
        "incomplete_waterbody_coverage",
        "not_a_waterbody",
        "pre_existing_buildings",
        "cloudy_or_artifact",
        "borderline_mud_vs_fill",
    )

    # Empty / NaN inputs
    assert vp.serialize_quality_flags(None) == ""
    assert vp.serialize_quality_flags([]) == ""
    assert vp.serialize_quality_flags("") == ""
    assert vp.serialize_quality_flags(float("nan")) == ""
    assert vp.parse_quality_flags(None) == []
    assert vp.parse_quality_flags("") == []
    assert vp.parse_quality_flags("   ;  ") == []
    assert vp.parse_quality_flags(float("nan")) == []
    assert vp.parse_quality_flags(pd.NA) == []

    # Deduplication, trimming, alphabetical sorting, and round-trip
    raw_flags = [
        " not_a_waterbody ",
        "incorrect_boundary",
        "not_a_waterbody",
        "borderline_mud_vs_fill",
        "",
    ]
    serialized = vp.serialize_quality_flags(raw_flags)
    assert serialized == "borderline_mud_vs_fill;incorrect_boundary;not_a_waterbody"
    assert vp.parse_quality_flags(serialized) == [
        "borderline_mud_vs_fill",
        "incorrect_boundary",
        "not_a_waterbody",
    ]
    assert (
        vp.serialize_quality_flags("cloudy_or_artifact ; pre_existing_buildings ; cloudy_or_artifact")
        == "cloudy_or_artifact;pre_existing_buildings"
    )
    assert vp.parse_quality_flags(" a ; b ; a ; ") == ["a", "b"]

    # Validation rejects unknown flags
    with pytest.raises(ValueError, match="Invalid quality flag"):
        vp.serialize_quality_flags(["incorrect_boundary", "bogus_flag"])


def test_legacy_11_column_csv_backwards_compatible_loading(tmp_path: Path) -> None:
    _, labels_dir, df = _make_synthetic_candidates_fixture(tmp_path)
    legacy_path = labels_dir / "pilot_annotator_a.csv"
    legacy_path.parent.mkdir(parents=True, exist_ok=True)

    legacy_row = {
        "pair_id": df.iloc[0]["pair_id"],
        "lake_id": df.iloc[0]["lake_id"],
        "split": df.iloc[0]["split"],
        "t1_year": int(df.iloc[0]["t1_year"]),
        "t2_year": int(df.iloc[0]["t2_year"]),
        "t3_year": int(df.iloc[0]["t3_year"]),
        "auto_class": df.iloc[0]["auto_class"],
        "human_label": "construction",
        "notes": "legacy note",
        "annotator": "annotator_a",
        "timestamp_utc": "2026-01-15T10:00:00Z",
    }
    assert tuple(legacy_row.keys()) == vp.LEGACY_LABEL_COLUMNS
    pd.DataFrame([legacy_row]).to_csv(legacy_path, index=False)

    loaded = vp.load_labels(legacy_path)
    assert list(loaded.columns) == list(vp.LABEL_COLUMNS)
    assert len(loaded) == 1
    assert loaded.iloc[0]["quality_flags"] == ""
    assert loaded.iloc[0]["notes"] == "legacy note"

    summary = vp.compute_label_summary(df, loaded)
    assert summary["flagged_count"] == 0
    assert all(v == 0 for v in summary["flag_counts"].values())
    assert vp.filter_candidates(df, loaded, flagged_only=True).empty

    # Upserting a new patch upgrades the CSV to 12 columns cleanly
    vp.upsert_label(
        label_path=legacy_path,
        candidate_row=df.iloc[1].to_dict(),
        human_label="discard",
        annotator="annotator_a",
        notes="shifted polygon",
        quality_flags=["incorrect_boundary"],
    )
    reloaded = vp.load_labels(legacy_path)
    assert list(reloaded.columns) == list(vp.LABEL_COLUMNS)
    assert len(reloaded) == 2
    row0 = reloaded.loc[reloaded["pair_id"] == df.iloc[0]["pair_id"]].iloc[0]
    row1 = reloaded.loc[reloaded["pair_id"] == df.iloc[1]["pair_id"]].iloc[0]
    assert row0["quality_flags"] == ""
    assert row1["quality_flags"] == "incorrect_boundary"


def test_upsert_flags_filtering_and_summary_counts(tmp_path: Path) -> None:
    _, labels_dir, df = _make_synthetic_candidates_fixture(tmp_path)
    label_a = vp.get_label_csv_path("pilot", "annotator_a", labels_dir)

    vp.upsert_label(
        label_path=label_a,
        candidate_row=df.iloc[0].to_dict(),
        human_label="discard",
        annotator="annotator_a",
        notes="wrong boundary + urban block",
        quality_flags=["not_a_waterbody", "incorrect_boundary", "not_a_waterbody"],
    )
    vp.upsert_label(
        label_path=label_a,
        candidate_row=df.iloc[1].to_dict(),
        human_label="weeds",
        annotator="annotator_a",
        notes="clean weeds patch",
    )
    vp.upsert_label(
        label_path=label_a,
        candidate_row=df.iloc[2].to_dict(),
        human_label="seasonal",
        annotator="annotator_a",
        notes="borderline mud",
        quality_flags=["borderline_mud_vs_fill", "incorrect_boundary"],
    )

    reloaded = vp.load_labels(label_a)
    row0 = reloaded.loc[reloaded["pair_id"] == df.iloc[0]["pair_id"]].iloc[0]
    assert row0["human_label"] == "discard"
    assert row0["quality_flags"] == "incorrect_boundary;not_a_waterbody"

    # flagged_only=True returns only flagged patches sorted by auto_score desc (0.91, 0.82)
    flagged_default = vp.filter_candidates(df, reloaded, flagged_only=True)
    flagged_explicit = vp.filter_candidates(
        df, reloaded, unlabelled_only=False, flagged_only=True
    )
    assert list(flagged_default["pair_id"]) == [
        df.iloc[0]["pair_id"],
        df.iloc[2]["pair_id"],
    ]
    assert list(flagged_explicit["pair_id"]) == list(flagged_default["pair_id"])

    # Combining flagged_only with split filter
    flagged_test = vp.filter_candidates(df, reloaded, flagged_only=True, split="test")
    assert list(flagged_test["pair_id"]) == [df.iloc[2]["pair_id"]]

    # Summary flag counts
    summary = vp.compute_label_summary(df, reloaded)
    assert summary["labelled_count"] == 3
    assert summary["flagged_count"] == 2
    assert summary["flag_counts"] == {
        "incorrect_boundary": 2,
        "incomplete_waterbody_coverage": 0,
        "not_a_waterbody": 1,
        "pre_existing_buildings": 0,
        "cloudy_or_artifact": 0,
        "borderline_mud_vs_fill": 1,
    }


def test_blind_test_mode_isolates_quality_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patches_dir, labels_dir, df = _make_synthetic_candidates_fixture(tmp_path)
    monkeypatch.setenv("VERIFY_PATCHES_ROOT", str(patches_dir))
    monkeypatch.setenv("VERIFY_LABELS_ROOT", str(labels_dir))
    monkeypatch.setenv("VERIFY_DISABLE_HIGHRES", "1")

    test_pair_id = str(df.loc[df["split"] == "test", "pair_id"].iloc[0])

    at = AppTest.from_file(APP_SCRIPT, default_timeout=15)
    at.run()
    assert not at.exception

    # Annotator A filters to test split, checks 2 flags, and clicks Flag & Discard
    at.sidebar.selectbox(key="verify_split_filter").set_value("test").run()
    assert not at.exception
    at.checkbox(
        key=f"flag_annotator_a_pilot_{test_pair_id}_incorrect_boundary"
    ).check()
    at.checkbox(
        key=f"flag_annotator_a_pilot_{test_pair_id}_borderline_mud_vs_fill"
    ).check()
    at.text_input(key=f"notes_annotator_a_pilot_{test_pair_id}").set_value(
        "SECRET_A_FLAG_NOTE"
    )
    at.button(key="label_btn_flag_and_discard").click().run()
    assert not at.exception

    saved_a = vp.load_labels(labels_dir / "pilot_annotator_a.csv")
    assert len(saved_a) == 1
    assert saved_a.iloc[0]["human_label"] == "discard"
    assert (
        saved_a.iloc[0]["quality_flags"]
        == "borderline_mud_vs_fill;incorrect_boundary"
    )

    # Switch to Annotator B: zero leakage of A's quality_flags, counts, or notes
    at.sidebar.selectbox(key="verify_annotator_select").set_value("annotator_b").run()
    assert not at.exception
    assert any("Flagged Issues (0 patches)" in m.value for m in at.sidebar.markdown)
    for flag_id in vp.VALID_QUALITY_FLAGS:
        assert (
            at.checkbox(key=f"flag_annotator_b_pilot_{test_pair_id}_{flag_id}").value
            is False
        )
    all_text = " ".join(
        [
            *(m.value for m in at.markdown),
            *(c.value for c in at.caption),
            *(i.value for i in at.info),
        ]
    )
    assert "SECRET_A_FLAG_NOTE" not in all_text
    assert not (labels_dir / "pilot_annotator_b.csv").exists()

    # Enabling Flagged issues only for Annotator B shows 0 patches (never A's)
    at.sidebar.checkbox(key="verify_flagged_only").check().run()
    assert not at.exception
    assert any("No patches flagged by `annotator_b`" in i.value for i in at.info)


def test_apptest_quality_flags_checkboxes_and_flag_and_discard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    patches_dir, labels_dir, df = _make_synthetic_candidates_fixture(tmp_path)
    monkeypatch.setenv("VERIFY_PATCHES_ROOT", str(patches_dir))
    monkeypatch.setenv("VERIFY_LABELS_ROOT", str(labels_dir))
    monkeypatch.setenv("VERIFY_DISABLE_HIGHRES", "1")

    # Sorted by auto_score desc: [0] 0.91, [2] 0.82, [1] 0.67
    p1_id = str(df.iloc[0]["pair_id"])
    p2_id = str(df.iloc[2]["pair_id"])
    p3_id = str(df.iloc[1]["pair_id"])

    at = AppTest.from_file(APP_SCRIPT, default_timeout=15)
    at.run()
    assert not at.exception

    # Patch #1: check 2 flags + click Flag & Discard
    at.checkbox(key=f"flag_annotator_a_pilot_{p1_id}_incorrect_boundary").check()
    at.checkbox(
        key=f"flag_annotator_a_pilot_{p1_id}_incomplete_waterbody_coverage"
    ).check()
    at.button(key="label_btn_flag_and_discard").click().run()
    assert not at.exception

    # Patch #2: checkbox state must NOT bleed from Patch #1
    for flag_id in vp.VALID_QUALITY_FLAGS:
        assert at.checkbox(key=f"flag_annotator_a_pilot_{p2_id}_{flag_id}").value is False

    # Patch #2: check pre_existing_buildings + click 0: no_change
    at.checkbox(key=f"flag_annotator_a_pilot_{p2_id}_pre_existing_buildings").check()
    at.button(key="label_btn_no_change").click().run()
    assert not at.exception

    # Patch #3: click Flag & Discard with NO flags checked -> discards + shows gentle warning
    at.button(key="label_btn_flag_and_discard").click().run()
    assert not at.exception
    assert any("no quality flags checked" in w.value for w in at.warning)

    saved = vp.load_labels(labels_dir / "pilot_annotator_a.csv").set_index("pair_id")
    assert saved.loc[p1_id, "human_label"] == "discard"
    assert (
        saved.loc[p1_id, "quality_flags"]
        == "incomplete_waterbody_coverage;incorrect_boundary"
    )
    assert saved.loc[p2_id, "human_label"] == "no_change"
    assert saved.loc[p2_id, "quality_flags"] == "pre_existing_buildings"
    assert saved.loc[p3_id, "human_label"] == "discard"
    assert saved.loc[p3_id, "quality_flags"] == ""

    # Sidebar shows Flagged Issues (2 patches) and Flagged issues only filter works
    assert any("Flagged Issues (2 patches)" in m.value for m in at.sidebar.markdown)
    at.sidebar.checkbox(key="verify_flagged_only").check().run()
    assert not at.exception
    assert any("#1 of 2" in str(m.value) for m in at.metric)
    # Patch #1's saved flags are pre-populated
    assert at.checkbox(key=f"flag_annotator_a_pilot_{p1_id}_incorrect_boundary").value is True
    assert (
        at.checkbox(
            key=f"flag_annotator_a_pilot_{p1_id}_incomplete_waterbody_coverage"
        ).value
        is True
    )
    assert at.checkbox(key=f"flag_annotator_a_pilot_{p1_id}_not_a_waterbody").value is False


def test_apptest_highres_view_modes_overlays_false_color_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st.cache_data.clear()
    patches_dir, labels_dir, _ = _make_synthetic_candidates_fixture(tmp_path)
    monkeypatch.setenv("VERIFY_PATCHES_ROOT", str(patches_dir))
    monkeypatch.setenv("VERIFY_LABELS_ROOT", str(labels_dir))
    monkeypatch.delenv("VERIFY_DISABLE_HIGHRES", raising=False)

    fake_hr_png = _make_png_bytes((360, 140), (20, 80, 130))
    fake_fc_png = _make_png_bytes((360, 140), (190, 35, 50))
    hr_calls: list[tuple[str, str, bool, bool]] = []
    layer_calls: list[tuple[str, ...]] = []
    prefetch_calls: list[tuple[str, bool]] = []

    def _fake_render_highres(
        candidate_row: dict[str, Any],
        boundaries_dir: str | Path,
        *,
        view_mode: str = "tight",
        show_overlays: bool = True,
        high_detail: bool = False,
        reference_layers: tuple[str, ...] = (),
        **_: Any,
    ) -> tuple[bytes, dict[str, Any]]:
        layer_calls.append(tuple(reference_layers))
        hr_calls.append(
            (str(candidate_row["pair_id"]), view_mode, bool(show_overlays), bool(high_detail))
        )
        years = (
            [int(candidate_row["t3_year"])]
            if view_mode == "overview"
            else [
                int(candidate_row["t1_year"]),
                int(candidate_row["t2_year"]),
                int(candidate_row["t3_year"]),
            ]
        )
        zoom = 17 if (view_mode == "tight" and high_detail) else 16
        return fake_hr_png, {
            "view_mode": view_mode,
            "years": years,
            "release_dates": {yr: f"{yr}-01-20" for yr in years},
            "zoom": zoom,
            "high_detail": high_detail,
            "tiles_total": 4,
            "tiles_cached": 4,
            "tiles_fetched": 0,
            "failed_tiles": 0,
            "show_overlays": show_overlays,
        }

    def _fake_prefetch(
        rows: Any,
        boundaries_dir: str | Path,
        *,
        view_mode: str = "tight",
        high_detail: bool = False,
        **_: Any,
    ) -> None:
        prefetch_calls.append((view_mode, bool(high_detail)))

    with (
        patch(
            "src.data.highres_imagery.resolve_boundaries_dir",
            return_value=tmp_path / "boundaries",
        ),
        patch(
            "src.data.highres_imagery.render_highres_strip",
            side_effect=_fake_render_highres,
        ),
        patch(
            "src.data.highres_imagery.prefetch_highres_patches",
            side_effect=_fake_prefetch,
        ),
        patch(
            "src.data.highres_imagery.render_sentinel2_false_color_strip",
            return_value=fake_fc_png,
        ),
    ):
        at = AppTest.from_file(APP_SCRIPT, default_timeout=15)
        at.run()
        assert not at.exception
        assert hr_calls[-1][1:] == ("tight", True, False)
        assert prefetch_calls[-1] == ("tight", False)

        # Toggle Ultra-HD (Zoom 17) on -> new cache entry with high_detail=True
        at.checkbox(key="highres_ultra_hd").check().run()
        assert not at.exception
        assert hr_calls[-1][1:] == ("tight", True, True)
        assert prefetch_calls[-1] == ("tight", True)
        at.checkbox(key="highres_ultra_hd").uncheck().run()
        assert not at.exception

        # Switch tight -> context -> overview -> tight (last one hits cache!)
        at.segmented_control(key="highres_view_mode").set_value("context").run()
        assert not at.exception
        assert hr_calls[-1][1:] == ("context", True, False)

        at.segmented_control(key="highres_view_mode").set_value("overview").run()
        assert not at.exception
        assert hr_calls[-1][1:] == ("overview", True, False)
        count_before_cache_hit = len(hr_calls)

        at.segmented_control(key="highres_view_mode").set_value("tight").run()
        assert not at.exception
        assert len(hr_calls) == count_before_cache_hit

        # Boundary comparison: refined core only by default, each reference layer in one click
        assert set(layer_calls) == {()}
        at.checkbox(key="highres_show_osm").check().run()
        assert not at.exception
        assert layer_calls[-1] == ("osm_lake",)
        at.checkbox(key="highres_show_jrc").check().run()
        assert not at.exception
        assert layer_calls[-1] == ("osm_lake", "jrc_historical")

        # Toggle overlays off -> new cache entry with show_overlays=False
        at.checkbox(key="highres_show_overlays").uncheck().run()
        assert not at.exception
        assert hr_calls[-1][1:] == ("tight", False, False)
        assert layer_calls[-1] == ()

        # Toggle High-Res Wayback off -> offline caption shown
        at.checkbox(key="highres_enabled").uncheck().run()
        assert not at.exception
        assert any("offline mode" in c.value for c in at.caption)

        # Enable Sentinel-2 False-Color NIR (mock returns PNG bytes)
        at.checkbox(key="s2_show_false_color").check().run()
        assert not at.exception
        assert not any("requires local .npz arrays" in c.value for c in at.caption)

    # Verify friendly fallback caption when .npz is absent (returns None)
    st.cache_data.clear()
    with (
        patch(
            "src.data.highres_imagery.resolve_boundaries_dir",
            return_value=tmp_path / "boundaries",
        ),
        patch(
            "src.data.highres_imagery.render_highres_strip",
            side_effect=RuntimeError("simulated network outage"),
        ),
        patch(
            "src.data.highres_imagery.render_sentinel2_false_color_strip",
            return_value=None,
        ),
    ):
        at_err = AppTest.from_file(APP_SCRIPT, default_timeout=15)
        at_err.run()
        assert not at_err.exception
        assert any("simulated network outage" in w.value for w in at_err.warning)

        at_err.checkbox(key="s2_show_false_color").check().run()
        assert not at_err.exception
        assert any(
            "False-color NIR requires local .npz arrays (optional)." in c.value
            for c in at_err.caption
        )


def test_real_full_highres_and_false_color_wiring_if_present(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify real full boundaries + real .npz false-color rendering + mocked Wayback AppTest."""
    if not FULL_CANDIDATES_CSV.is_file():
        pytest.skip("data/patches/full/candidates.csv not present")

    from src.data import highres_imagery

    st.cache_data.clear()
    bdir = highres_imagery.resolve_boundaries_dir("full")
    assert bdir is not None and (bdir / "lakes_boundaries.gpkg").is_file()

    candidates_df = vp.load_candidates(FULL_CANDIDATES_CSV)
    first_row = candidates_df.iloc[0].to_dict()
    fc_bytes = highres_imagery.render_sentinel2_false_color_strip(
        first_row["array_path"], first_row
    )
    assert fc_bytes is not None and len(fc_bytes) > 100

    tmp_labels = tmp_path / "labels"
    monkeypatch.setenv("VERIFY_PATCHES_ROOT", str(Path("data/patches").resolve()))
    monkeypatch.setenv("VERIFY_LABELS_ROOT", str(tmp_labels))
    monkeypatch.delenv("VERIFY_DISABLE_HIGHRES", raising=False)

    fake_png = _make_png_bytes((400, 160), (40, 100, 140))
    seen_modes: list[str] = []

    def _fake_hr(
        candidate_row: dict[str, Any],
        boundaries_dir: str | Path,
        *,
        view_mode: str = "tight",
        show_overlays: bool = True,
        high_detail: bool = False,
        **_: Any,
    ) -> tuple[bytes, dict[str, Any]]:
        assert Path(boundaries_dir).is_dir()
        seen_modes.append(view_mode)
        return fake_png, {
            "view_mode": view_mode,
            "years": [int(candidate_row["t1_year"]), int(candidate_row["t2_year"]), int(candidate_row["t3_year"])],
            "release_dates": {
                int(candidate_row["t1_year"]): "2019-01-31",
                int(candidate_row["t2_year"]): "2021-01-13",
                int(candidate_row["t3_year"]): "2023-01-11",
            },
            "zoom": 17 if high_detail else 16,
            "high_detail": high_detail,
            "tiles_total": 4,
            "tiles_cached": 4,
            "tiles_fetched": 0,
            "failed_tiles": 0,
            "show_overlays": show_overlays,
        }

    with (
        patch("src.data.highres_imagery.render_highres_strip", side_effect=_fake_hr),
        patch("src.data.highres_imagery.prefetch_highres_patches", return_value=None),
    ):
        at = AppTest.from_file(APP_SCRIPT, default_timeout=20)
        at.run()
        assert not at.exception
        at.sidebar.selectbox(key="verify_run_select").set_value("full").run()
        assert not at.exception
        assert at.sidebar.checkbox(key="verify_assigned_only_full").value is True
        assert "chennai_korattur_lake" not in at.sidebar.selectbox(key="verify_lake_filter").options
        n_assigned = len(vp.filter_assigned_candidates(candidates_df, "annotator_a"))
        assert any(f"#1 of {n_assigned}" in str(m.value) for m in at.metric)
        at.segmented_control(key="highres_view_mode").set_value("overview").run()
        assert not at.exception
        at.checkbox(key="s2_show_false_color").check().run()
        assert not at.exception

    assert "tight" in seen_modes
    assert "overview" in seen_modes


def test_filter_assigned_candidates_full_split() -> None:
    if not FULL_CANDIDATES_CSV.is_file():
        pytest.skip("data/patches/full/candidates.csv not present")

    candidates_df = vp.load_candidates(FULL_CANDIDATES_CSV)
    a_df = vp.filter_assigned_candidates(candidates_df, "annotator_a")
    b_df = vp.filter_assigned_candidates(candidates_df, "annotator_b")

    # Counts follow the local candidates.csv, so re-mining does not need new magic numbers.
    n_test = int((candidates_df["split"] == "test").sum())
    assert n_test > 0
    for annotator, df in (("annotator_a", a_df), ("annotator_b", b_df)):
        assigned = set(vp.ANNOTATOR_ASSIGNED_TRAIN_LAKES[annotator])
        n_train = int(candidates_df["lake_id"].isin(assigned).sum())
        assert (df["split"] == "test").sum() == n_test
        assert len(df) == n_test + n_train
    assert len(a_df) + len(b_df) == len(candidates_df) + n_test
    assert "chennai_korattur_lake" not in set(a_df["lake_id"])
    assert "chennai_ambattur_lake" not in set(b_df["lake_id"])
    assert set(a_df.loc[a_df["split"] == "train", "lake_id"]).isdisjoint(
        set(b_df.loc[b_df["split"] == "train", "lake_id"])
    )
