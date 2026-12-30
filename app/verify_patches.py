"""Stage 4 Streamlit Human Verification Clicker for Lake Encroachment patches.

Run with:
    uv run streamlit run app/verify_patches.py

All data/CSV/filtering helpers in this module are pure functions and can be
imported directly in unit tests without starting a Streamlit server.
"""

from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATCHES_DIR = REPO_ROOT / "data" / "patches"
DEFAULT_LABELS_DIR = REPO_ROOT / "data" / "labels"
DEFAULT_RUBRIC_PATH = REPO_ROOT / "docs" / "LABELLING_RUBRIC.md"

VALID_ANNOTATORS: tuple[str, ...] = ("annotator_a", "annotator_b")
TARGET_CLASSES: tuple[str, ...] = (
    "no_change",
    "seasonal",
    "weeds",
    "construction",
)
DISCARD_LABEL = "discard"
VALID_HUMAN_LABELS: tuple[str, ...] = (*TARGET_CLASSES, DISCARD_LABEL)

LABEL_BUTTON_SPECS: tuple[tuple[str, str], ...] = (
    ("0: no_change", "no_change"),
    ("1: seasonal", "seasonal"),
    ("2: weeds", "weeds"),
    ("3: construction", "construction"),
    ("discard", "discard"),
)

CANDIDATE_REQUIRED_COLUMNS: tuple[str, ...] = (
    "pair_id",
    "lake_id",
    "lake_name",
    "region",
    "split",
    "t1_year",
    "t2_year",
    "t3_year",
    "row_px",
    "col_px",
    "center_lat",
    "center_lon",
    "lake_overlap_frac",
    "auto_class",
    "auto_score",
    "ndwi_loss_frac",
    "ndvi_gain_frac",
    "ob_gain_frac",
    "dw_built_gain_frac",
    "dw_veg_gain_frac",
    "dw_bare_t2_water_t3_frac",
    "array_path",
    "preview_path",
    "google_earth_url",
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
    "notes",
    "annotator",
    "timestamp_utc",
)

_PREFERRED_RUN_ORDER: tuple[str, ...] = ("pilot", "full")
_CUSTOM_RUN_OPTION = "custom"


def get_runtime_paths() -> tuple[Path, Path, Path]:
    """Resolve patches dir, labels dir, and rubric path (overridable via env vars)."""
    patches_dir = Path(os.environ.get("VERIFY_PATCHES_ROOT", str(DEFAULT_PATCHES_DIR)))
    labels_dir = Path(os.environ.get("VERIFY_LABELS_ROOT", str(DEFAULT_LABELS_DIR)))
    rubric_path = Path(os.environ.get("VERIFY_RUBRIC_PATH", str(DEFAULT_RUBRIC_PATH)))
    return patches_dir, labels_dir, rubric_path


def sanitize_run_name(name: str) -> str:
    """Normalize a run identifier so output label filenames stay clean and safe."""
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return cleaned or "custom"


def infer_run_name_from_path(candidates_path: str | Path) -> str:
    """Infer a safe run name from a candidates.csv path."""
    path = Path(candidates_path)
    if path.parent.name and path.parent.name.lower() not in {"patches", "data", "."}:
        return sanitize_run_name(path.parent.name)
    return sanitize_run_name(path.stem or "custom")


def discover_available_runs(patches_dir: str | Path = DEFAULT_PATCHES_DIR) -> list[str]:
    """Auto-detect dataset runs under data/patches/<run>/candidates.csv.

    Orders 'pilot' and 'full' first when present, followed by any additional runs
    sorted alphabetically.
    """
    root = Path(patches_dir)
    if not root.exists() or not root.is_dir():
        return []

    found: list[str] = []
    for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if child.is_dir() and (child / "candidates.csv").is_file():
            found.append(child.name)

    ordered: list[str] = [r for r in _PREFERRED_RUN_ORDER if r in found]
    ordered.extend(r for r in found if r not in ordered)
    return ordered


def get_candidates_csv_path(
    run_name: str,
    patches_dir: str | Path = DEFAULT_PATCHES_DIR,
) -> Path:
    """Return the canonical candidates.csv path for a named dataset run."""
    return Path(patches_dir) / run_name / "candidates.csv"


def get_label_csv_path(
    run_name: str,
    annotator: str,
    labels_dir: str | Path = DEFAULT_LABELS_DIR,
) -> Path:
    """Return the strict per-annotator CSV path: data/labels/<run>_<annotator>.csv.

    Strict blind dual-annotation separation: each annotator reads and writes ONLY
    their own file and never accesses the other annotator's CSV inside the app.
    """
    if annotator not in VALID_ANNOTATORS:
        raise ValueError(
            f"Invalid annotator {annotator!r}; expected one of {VALID_ANNOTATORS}."
        )
    safe_run = sanitize_run_name(run_name)
    return Path(labels_dir) / f"{safe_run}_{annotator}.csv"


def validate_candidates_df(df: pd.DataFrame) -> None:
    """Validate that a candidates DataFrame contains all required schema columns."""
    missing = [col for col in CANDIDATE_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Candidates CSV is missing required columns: {', '.join(missing)}"
        )


def load_candidates(candidates_path: str | Path) -> pd.DataFrame:
    """Load and validate a candidate patches CSV."""
    path = Path(candidates_path)
    if not path.is_file():
        raise FileNotFoundError(f"Candidates CSV not found: {path}")

    df = pd.read_csv(path, dtype={"pair_id": str, "lake_id": str, "split": str})
    validate_candidates_df(df)

    df = df.copy()
    df["pair_id"] = df["pair_id"].astype(str)
    df["lake_id"] = df["lake_id"].astype(str)
    df["lake_name"] = df["lake_name"].fillna("").astype(str)
    df["region"] = df["region"].fillna("").astype(str)
    df["split"] = df["split"].fillna("").astype(str)
    df["auto_class"] = df["auto_class"].fillna("").astype(str)
    df["auto_score"] = pd.to_numeric(df["auto_score"], errors="coerce").fillna(0.0)
    return df


def empty_labels_df() -> pd.DataFrame:
    """Create an empty labels DataFrame matching the exact output schema."""
    return pd.DataFrame(columns=list(LABEL_COLUMNS))


def load_labels(label_path: str | Path) -> pd.DataFrame:
    """Load an annotator's label CSV if it exists, or return an empty DataFrame."""
    path = Path(label_path)
    if not path.is_file() or path.stat().st_size == 0:
        return empty_labels_df()

    df = pd.read_csv(
        path,
        dtype={
            "pair_id": str,
            "lake_id": str,
            "split": str,
            "auto_class": str,
            "human_label": str,
            "notes": str,
            "annotator": str,
            "timestamp_utc": str,
        },
        keep_default_na=False,
    )
    missing = [col for col in LABEL_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Label CSV {path} is missing required columns: {', '.join(missing)}"
        )

    df = df.loc[:, list(LABEL_COLUMNS)].copy()
    if not df.empty:
        df["pair_id"] = df["pair_id"].astype(str)
        df["notes"] = df["notes"].fillna("").astype(str)
        df = df.drop_duplicates(subset=["pair_id"], keep="last").reset_index(drop=True)
    return df


def save_labels_atomic(labels_df: pd.DataFrame, label_path: str | Path) -> Path:
    """Atomically write labels DataFrame to CSV via temp file + fsync + os.replace."""
    path = Path(label_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    missing = [col for col in LABEL_COLUMNS if col not in labels_df.columns]
    if missing:
        raise ValueError(
            f"Cannot save labels; missing required columns: {', '.join(missing)}"
        )

    out_df = labels_df.loc[:, list(LABEL_COLUMNS)].copy()
    if not out_df.empty:
        out_df["pair_id"] = out_df["pair_id"].astype(str)
        out_df["notes"] = out_df["notes"].fillna("").astype(str)
        out_df = out_df.drop_duplicates(subset=["pair_id"], keep="last").reset_index(
            drop=True
        )

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.stem}_",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            out_df.to_csv(tmp_file, index=False)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    return path


def upsert_label(
    label_path: str | Path,
    candidate_row: Mapping[str, Any],
    human_label: str,
    annotator: str,
    notes: str = "",
    timestamp_utc: str | None = None,
) -> pd.DataFrame:
    """Upsert a single human label by pair_id and atomically persist to CSV."""
    if human_label not in VALID_HUMAN_LABELS:
        raise ValueError(
            f"Invalid human_label {human_label!r}; expected one of {VALID_HUMAN_LABELS}."
        )
    if annotator not in VALID_ANNOTATORS:
        raise ValueError(
            f"Invalid annotator {annotator!r}; expected one of {VALID_ANNOTATORS}."
        )

    pair_id = str(candidate_row["pair_id"]).strip()
    if not pair_id:
        raise ValueError("candidate_row['pair_id'] must be non-empty.")

    ts = timestamp_utc or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_notes = "" if notes is None or pd.isna(notes) else str(notes).strip()

    record: dict[str, Any] = {
        "pair_id": pair_id,
        "lake_id": str(candidate_row["lake_id"]),
        "split": str(candidate_row["split"]),
        "t1_year": int(candidate_row["t1_year"]),
        "t2_year": int(candidate_row["t2_year"]),
        "t3_year": int(candidate_row["t3_year"]),
        "auto_class": str(candidate_row["auto_class"]),
        "human_label": human_label,
        "notes": clean_notes,
        "annotator": annotator,
        "timestamp_utc": ts,
    }

    existing = load_labels(label_path)
    if existing.empty:
        records: list[dict[str, Any]] = [record]
    else:
        records = existing.to_dict(orient="records")
        replaced = False
        new_records: list[dict[str, Any]] = []
        for row_dict in records:
            if str(row_dict.get("pair_id", "")) == pair_id:
                if not replaced:
                    new_records.append(record)
                    replaced = True
            else:
                new_records.append(row_dict)
        if not replaced:
            new_records.append(record)
        records = new_records

    updated = pd.DataFrame(records, columns=list(LABEL_COLUMNS))
    save_labels_atomic(updated, label_path)
    return updated


def filter_candidates(
    candidates_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    unlabelled_only: bool = True,
    split: str = "all",
    lake_id: str = "all",
    auto_class: str = "all",
    sort_by_score_desc: bool = True,
) -> pd.DataFrame:
    """Filter candidate patches for the active annotator and sort deterministically."""
    df = candidates_df.copy()

    if unlabelled_only and not labels_df.empty:
        labelled_ids = set(labels_df["pair_id"].astype(str))
        df = df.loc[~df["pair_id"].astype(str).isin(labelled_ids)]

    if split and split != "all":
        df = df.loc[df["split"].astype(str) == split]

    if lake_id and lake_id != "all":
        df = df.loc[df["lake_id"].astype(str) == lake_id]

    if auto_class and auto_class != "all":
        df = df.loc[df["auto_class"].astype(str) == auto_class]

    if sort_by_score_desc:
        df = df.sort_values(
            by=["auto_score", "pair_id"],
            ascending=[False, True],
            kind="mergesort",
        )
    else:
        df = df.sort_values(by=["pair_id"], ascending=[True], kind="mergesort")

    return df.reset_index(drop=True)


def compute_label_summary(
    candidates_df: pd.DataFrame,
    labels_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute progress and per-class label counts for the active annotator only."""
    total = int(len(candidates_df))
    candidate_ids = set(candidates_df["pair_id"].astype(str)) if total > 0 else set()

    if labels_df.empty or total == 0:
        matched = empty_labels_df()
    else:
        matched = labels_df.loc[
            labels_df["pair_id"].astype(str).isin(candidate_ids)
        ].drop_duplicates(subset=["pair_id"], keep="last")

    labelled = int(len(matched))
    class_counts: dict[str, int] = {lbl: 0 for lbl in VALID_HUMAN_LABELS}
    if not matched.empty:
        counts = matched["human_label"].astype(str).value_counts()
        for lbl in VALID_HUMAN_LABELS:
            class_counts[lbl] = int(counts.get(lbl, 0))

    progress_frac = (labelled / total) if total > 0 else 0.0
    return {
        "total_candidates": total,
        "labelled_count": labelled,
        "unlabelled_count": max(0, total - labelled),
        "progress_frac": progress_frac,
        "class_counts": class_counts,
    }


def resolve_preview_path(
    preview_path_str: str,
    candidates_csv_path: str | Path | None = None,
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Resolve a preview PNG path cleanly across relative repo paths and custom runs."""
    raw = Path(str(preview_path_str))
    if raw.is_absolute():
        return raw

    candidates: list[Path] = [Path.cwd() / raw, repo_root / raw]
    if candidates_csv_path is not None:
        csv_parent = Path(candidates_csv_path).resolve().parent
        candidates.append(csv_parent / raw)
        candidates.append(csv_parent / "previews" / raw.name)

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def load_rubric_markdown(rubric_path: str | Path = DEFAULT_RUBRIC_PATH) -> str:
    """Load docs/LABELLING_RUBRIC.md for display in the collapsible sidebar expander."""
    path = Path(rubric_path)
    if path.is_file():
        return path.read_text(encoding="utf-8")
    return f"Labelling rubric file not found at `{path}`."


def format_metric_pct(value: Any) -> str:
    """Format a 0..1 fractional metric cleanly for UI metric chips."""
    try:
        val = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if pd.isna(val):
        return "N/A"
    return f"{val * 100.0:.1f}%"


def _build_unique_options(values: Sequence[Any]) -> list[str]:
    cleaned = sorted({str(v) for v in values if pd.notna(v) and str(v).strip()})
    return ["all", *cleaned]


def main() -> None:
    """Render the Streamlit Human Verification Clicker application."""
    import streamlit as st

    st.set_page_config(
        page_title="Lake Encroachment — Patch Verification Clicker",
        layout="wide",
    )

    patches_dir, labels_dir, rubric_path = get_runtime_paths()
    detected_runs = discover_available_runs(patches_dir)
    run_options = (
        [*detected_runs, _CUSTOM_RUN_OPTION]
        if detected_runs
        else ["pilot", "full", _CUSTOM_RUN_OPTION]
    )

    st.sidebar.title("Verification Controls")

    selected_run = st.sidebar.selectbox(
        "Dataset run",
        options=run_options,
        index=0,
        key="verify_run_select",
    )

    if selected_run == _CUSTOM_RUN_OPTION:
        default_custom = str(get_candidates_csv_path("pilot", patches_dir))
        custom_path_str = st.sidebar.text_input(
            "Custom candidates.csv path",
            value=default_custom,
            key="verify_custom_csv_path",
        ).strip()
        candidates_path = Path(custom_path_str)
        active_run_name = infer_run_name_from_path(candidates_path)
    else:
        candidates_path = get_candidates_csv_path(selected_run, patches_dir)
        active_run_name = selected_run

    annotator = st.sidebar.selectbox(
        "Annotator ID",
        options=list(VALID_ANNOTATORS),
        index=0,
        key="verify_annotator_select",
    )

    # Strict blind dual-annotation: ONLY the active annotator's CSV is ever touched.
    label_path = get_label_csv_path(active_run_name, annotator, labels_dir)
    st.sidebar.caption(f"Saving strictly to: `{label_path}`")

    with st.sidebar.expander("Labelling Rubric", expanded=False):
        st.markdown(load_rubric_markdown(rubric_path))

    st.title("Stage 4 — Human Verification Clicker")

    if not candidates_path.is_file():
        st.warning(
            f"Candidate CSV not found at `{candidates_path}`.\n\n"
            "Run Stage 3 patch mining (`uv run python -m src.data.mine_patches ...`) "
            "or select `custom` in the sidebar to point to an existing `candidates.csv`."
        )
        return

    try:
        candidates_df = load_candidates(candidates_path)
    except Exception as exc:
        st.error(f"Failed to load candidates CSV `{candidates_path}`: {exc}")
        return

    try:
        labels_df = load_labels(label_path)
    except Exception as exc:
        st.error(f"Failed to load annotator labels `{label_path}`: {exc}")
        return

    # Sidebar progress & class-count summary for the active annotator ONLY
    summary = compute_label_summary(candidates_df, labels_df)
    st.sidebar.divider()
    st.sidebar.subheader(f"Progress ({annotator})")
    st.sidebar.progress(
        summary["progress_frac"],
        text=(
            f"{summary['labelled_count']} / {summary['total_candidates']} labelled "
            f"({summary['progress_frac'] * 100.0:.1f}%)"
        ),
    )

    count_lines = [
        f"- **{lbl}**: {summary['class_counts'][lbl]}" for lbl in VALID_HUMAN_LABELS
    ]
    st.sidebar.markdown("\n".join(count_lines))

    # Sidebar filters
    st.sidebar.divider()
    st.sidebar.subheader("Filters")
    unlabelled_only = st.sidebar.checkbox(
        "Unlabelled only",
        value=True,
        key="verify_unlabelled_only",
    )
    split_filter = st.sidebar.selectbox(
        "Split",
        options=["all", "train", "test"],
        index=0,
        key="verify_split_filter",
    )

    lake_subset_df = (
        candidates_df
        if split_filter == "all"
        else candidates_df.loc[candidates_df["split"].astype(str) == split_filter]
    )
    lake_options = _build_unique_options(lake_subset_df["lake_id"].tolist())
    lake_filter = st.sidebar.selectbox(
        "Lake ID",
        options=lake_options,
        index=0,
        key="verify_lake_filter",
    )

    auto_class_options = _build_unique_options(candidates_df["auto_class"].tolist())
    auto_class_filter = st.sidebar.selectbox(
        "Auto class",
        options=auto_class_options,
        index=0,
        key="verify_auto_class_filter",
    )

    sort_by_score_desc = st.sidebar.checkbox(
        "Sort by auto_score (desc)",
        value=True,
        key="verify_sort_score_desc",
    )

    filtered_df = filter_candidates(
        candidates_df,
        labels_df,
        unlabelled_only=unlabelled_only,
        split=split_filter,
        lake_id=lake_filter,
        auto_class=auto_class_filter,
        sort_by_score_desc=sort_by_score_desc,
    )

    filter_signature = (
        str(candidates_path),
        annotator,
        unlabelled_only,
        split_filter,
        lake_filter,
        auto_class_filter,
        sort_by_score_desc,
    )
    if st.session_state.get("verify_filter_sig") != filter_signature:
        st.session_state["verify_filter_sig"] = filter_signature
        st.session_state["verify_cursor"] = 0

    total_filtered = len(filtered_df)
    if total_filtered == 0:
        if unlabelled_only and summary["total_candidates"] > 0:
            st.success(
                "All patches matching the current filters have been labelled by "
                f"`{annotator}`!"
            )
        else:
            st.info("No candidate patches match the active filters.")
        return

    cursor = int(st.session_state.get("verify_cursor", 0))
    cursor = max(0, min(cursor, total_filtered - 1))
    st.session_state["verify_cursor"] = cursor

    row = filtered_df.iloc[cursor]
    pair_id = str(row["pair_id"])
    split_val = str(row["split"])

    # Look up ONLY this annotator's prior label/notes for this pair_id
    existing_label = ""
    existing_notes = ""
    if not labels_df.empty:
        match = labels_df.loc[labels_df["pair_id"].astype(str) == pair_id]
        if not match.empty:
            existing_label = str(match.iloc[-1]["human_label"])
            existing_notes = str(match.iloc[-1]["notes"])

    # Patch header
    header_left, header_right = st.columns([3, 1])
    with header_left:
        st.subheader(
            f"{row['lake_name']} (`{row['lake_id']}`) — "
            f"{int(row['t1_year'])} -> {int(row['t2_year'])} ({int(row['t3_year'])})"
        )
        st.caption(
            f"Pair: `{pair_id}` | Split: `{split_val}` | "
            f"Auto: `{row['auto_class']}` (score `{float(row['auto_score']):.3f}`) | "
            f"Center: `({float(row['center_lat']):.5f}, {float(row['center_lon']):.5f})` | "
            f"Lake overlap: `{format_metric_pct(row['lake_overlap_frac'])}`"
        )
    with header_right:
        st.metric("Queue Position", f"#{cursor + 1} of {total_filtered}")

    if split_val == "test":
        st.info(
            "Held-out test lake (`split == test`): strict blind verification mode is "
            "active — the other annotator's labels are never loaded or displayed."
        )

    if existing_label:
        st.caption(f"Your saved label for this patch ({annotator}): `{existing_label}`")

    # Concise metric chips
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("NDWI loss", format_metric_pct(row["ndwi_loss_frac"]))
    c2.metric("NDVI gain", format_metric_pct(row["ndvi_gain_frac"]))
    c3.metric("OB gain", format_metric_pct(row["ob_gain_frac"]))
    c4.metric("DW built", format_metric_pct(row["dw_built_gain_frac"]))
    c5.metric("DW bare->water", format_metric_pct(row["dw_bare_t2_water_t3_frac"]))

    # 4-panel preview PNG at full width (read bytes so Windows handles stay unlocked)
    preview_file = resolve_preview_path(
        str(row["preview_path"]),
        candidates_csv_path=candidates_path,
    )
    if preview_file.is_file():
        st.image(
            preview_file.read_bytes(),
            caption=f"{pair_id} — {preview_file.name}",
            width="stretch",
        )
    else:
        st.warning(f"Preview image not found: `{row['preview_path']}`")

    # Prominent Google Earth historical imagery link button
    ge_url = str(row["google_earth_url"]).strip()
    if ge_url:
        st.link_button(
            "Open Patch in Google Earth Historical Imagery",
            url=ge_url,
            type="primary",
            width="stretch",
        )
    else:
        st.warning("No Google Earth URL available for this patch.")

    # Optional notes input (keyed per annotator/run/pair so notes never bleed across patches)
    notes_key = f"notes_{annotator}_{active_run_name}_{pair_id}"
    notes_value = st.text_input(
        "Notes (optional)",
        value=existing_notes,
        key=notes_key,
        placeholder="Optional note (e.g., roofs confirmed in 2022 GE imagery, cloudy corner)...",
    )

    # 5 large 1-click label buttons in a row
    st.markdown("#### Assign Human Label (instant atomic save)")
    btn_cols = st.columns(5)
    clicked_label: str | None = None
    for col, (btn_text, label_value) in zip(btn_cols, LABEL_BUTTON_SPECS):
        btn_type = "primary" if label_value == existing_label else "secondary"
        if col.button(
            btn_text,
            key=f"label_btn_{label_value}",
            type=btn_type,
            width="stretch",
        ):
            clicked_label = label_value

    if clicked_label is not None:
        upsert_label(
            label_path=label_path,
            candidate_row=row.to_dict(),
            human_label=clicked_label,
            annotator=annotator,
            notes=notes_value,
        )
        if not unlabelled_only and cursor < total_filtered - 1:
            st.session_state["verify_cursor"] = cursor + 1
        st.rerun()

    # Previous / Skip navigation
    nav_left, nav_mid, nav_right = st.columns([1, 3, 1])
    with nav_left:
        if st.button(
            "Previous",
            key="nav_previous",
            disabled=(cursor <= 0),
            width="stretch",
        ):
            st.session_state["verify_cursor"] = max(0, cursor - 1)
            st.rerun()
    with nav_mid:
        st.caption(
            "Tip: verify borderline `seasonal` vs `construction` patches in Google Earth "
            "Historical Imagery before clicking."
        )
    with nav_right:
        if st.button(
            "Skip",
            key="nav_skip",
            disabled=(cursor >= total_filtered - 1),
            width="stretch",
        ):
            st.session_state["verify_cursor"] = min(total_filtered - 1, cursor + 1)
            st.rerun()


if __name__ == "__main__":
    main()
