"""Stage 4 Streamlit Human Verification Clicker for Lake Encroachment patches.

Run with:
    uv run streamlit run app/verify_patches.py

All data/CSV/filtering helpers in this module are pure functions and can be
imported directly in unit tests without starting a Streamlit server.
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
DEFAULT_PATCHES_DIR = REPO_ROOT / "data" / "patches"
DEFAULT_LABELS_DIR = REPO_ROOT / "data" / "labels"
DEFAULT_RUBRIC_PATH = REPO_ROOT / "docs" / "LABELLING_RUBRIC.md"

VALID_ANNOTATORS: tuple[str, ...] = ("annotator_a", "annotator_b")

ANNOTATOR_ASSIGNED_TRAIN_LAKES: dict[str, frozenset[str]] = {
    "annotator_a": frozenset(
        {
            "chennai_thiruninravur_lake",
            "chennai_ambattur_lake",
            "chennai_perumbakkam_lake",
            "chennai_pakkam_lake",
            "chennai_ayanambakkam_lake",
            "chennai_ayapakkam_lake",
            "chennai_nanmangalam_lake",
            "chennai_keelkatalai_lake",
            "chennai_narayanapuram_lake",
            "chennai_manivakkam_lake",
            "chennai_chitlapakkam_lake",
            "chennai_araabath_lake",
        }
    ),
    "annotator_b": frozenset(
        {
            "chennai_korattur_lake",
            "chennai_retteri_lake",
            "chennai_padur_lake",
            "chennai_somangalam_lake",
            "chennai_porur_lake",
            "chennai_thiruneermalai_lake",
            "chennai_mambakkam_lake",
            "chennai_madambakkam_lake",
            "chennai_sembakkam_lake",
            "chennai_avadi_lake",
            "chennai_velachery_lake",
        }
    ),
}
ALL_ASSIGNED_TRAIN_LAKES: frozenset[str] = frozenset().union(
    *ANNOTATOR_ASSIGNED_TRAIN_LAKES.values()
)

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

HIGHRES_VIEW_MODES: tuple[tuple[str, str], ...] = (
    ("tight", "Tight Patch (+150 m)"),
    ("context", "Wider Context (+350 m)"),
    ("overview", "Whole Lake Overview"),
)
HIGHRES_VIEW_MODE_LABELS: dict[str, str] = dict(HIGHRES_VIEW_MODES)

QUALITY_FLAG_SPECS: tuple[tuple[str, str], ...] = (
    (
        "incorrect_boundary",
        "Incorrect lake boundary (wrong/shifted cyan polygon)",
    ),
    (
        "incomplete_waterbody_coverage",
        "No full waterbody coverage (boundary misses part of lake)",
    ),
    (
        "not_a_waterbody",
        "Not a waterbody (urban block, fishpond/aquaculture, dry field)",
    ),
    (
        "pre_existing_buildings",
        "Pre-existing buildings (already built before t1)",
    ),
    (
        "cloudy_or_artifact",
        "Cloudy / haze / shadow / imagery artifact",
    ),
    (
        "borderline_mud_vs_fill",
        "Borderline dry mud vs. soil fill (needs joint review)",
    ),
)
VALID_QUALITY_FLAGS: tuple[str, ...] = tuple(k for k, _ in QUALITY_FLAG_SPECS)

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
    "quality_flags",
    "notes",
    "annotator",
    "timestamp_utc",
)

LEGACY_LABEL_COLUMNS: tuple[str, ...] = tuple(
    col for col in LABEL_COLUMNS if col != "quality_flags"
)

_PREFERRED_RUN_ORDER: tuple[str, ...] = ("pilot", "full")
_CUSTOM_RUN_OPTION = "custom"


def get_runtime_paths() -> tuple[Path, Path, Path]:
    """Resolve patches dir, labels dir, and rubric path (overridable via env vars)."""
    patches_dir = Path(os.environ.get("VERIFY_PATCHES_ROOT", str(DEFAULT_PATCHES_DIR)))
    labels_dir = Path(os.environ.get("VERIFY_LABELS_ROOT", str(DEFAULT_LABELS_DIR)))
    rubric_path = Path(os.environ.get("VERIFY_RUBRIC_PATH", str(DEFAULT_RUBRIC_PATH)))
    return patches_dir, labels_dir, rubric_path


def is_highres_disabled_by_env() -> bool:
    """Return True when VERIFY_DISABLE_HIGHRES disables Wayback imagery by default."""
    val = os.environ.get("VERIFY_DISABLE_HIGHRES", "").strip().lower()
    return val in {"1", "true", "yes", "on"}


def _is_na_scalar(value: Any) -> bool:
    if isinstance(value, (str, bytes, list, tuple, set, dict, pd.Series, pd.Index)):
        return False
    try:
        res = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(res) if not hasattr(res, "__iter__") else False


def serialize_quality_flags(
    flags: Sequence[str] | Iterable[str] | None,
) -> str:
    """Validate, deduplicate, alphabetically sort, and ';'-join quality flags."""
    if flags is None or _is_na_scalar(flags):
        return ""
    if isinstance(flags, str):
        raw_tokens: Iterable[Any] = flags.split(";")
    else:
        raw_tokens = flags

    valid_set = set(VALID_QUALITY_FLAGS)
    unique_flags: set[str] = set()
    invalid: list[str] = []
    for item in raw_tokens:
        if item is None or _is_na_scalar(item):
            continue
        token = str(item).strip()
        if not token:
            continue
        if token not in valid_set:
            invalid.append(token)
        else:
            unique_flags.add(token)

    if invalid:
        bad_list = ", ".join(sorted(set(invalid)))
        raise ValueError(
            f"Invalid quality flag(s): {bad_list}; "
            f"expected subset of {VALID_QUALITY_FLAGS}."
        )

    return ";".join(sorted(unique_flags))


def parse_quality_flags(raw: Any) -> list[str]:
    """Parse a serialized quality_flags value into a deduplicated list of flag IDs."""
    if raw is None or _is_na_scalar(raw):
        return []
    if isinstance(raw, str):
        tokens: Iterable[Any] = raw.split(";")
    elif isinstance(raw, Iterable):
        tokens = raw
    else:
        tokens = str(raw).split(";")

    parsed: list[str] = []
    seen: set[str] = set()
    for token in tokens:
        if token is None or _is_na_scalar(token):
            continue
        item = str(token).strip()
        if item and item not in seen:
            seen.add(item)
            parsed.append(item)
    return parsed


def format_highres_caption(
    meta: Mapping[str, Any] | None,
    view_mode: str,
) -> str:
    """Format a crisp Wayback imagery caption with release dates and lag reminder."""
    mode_label = HIGHRES_VIEW_MODE_LABELS.get(view_mode, view_mode)
    parts: list[str] = [f"Esri World Imagery Wayback ({mode_label})"]

    if isinstance(meta, Mapping):
        release_dates = meta.get("release_dates")
        years = meta.get("years")
        date_tokens: list[str] = []
        if isinstance(release_dates, Mapping):
            for yr, dt in release_dates.items():
                date_tokens.append(f"{yr}: {dt}")
        elif isinstance(release_dates, (list, tuple)):
            if isinstance(years, (list, tuple)) and len(years) == len(release_dates):
                for yr, dt in zip(years, release_dates):
                    date_tokens.append(f"{yr}: {dt}")
            else:
                date_tokens.extend(
                    str(dt).strip() for dt in release_dates if str(dt).strip()
                )
        elif isinstance(release_dates, str) and release_dates.strip():
            date_tokens.append(release_dates.strip())

        if date_tokens:
            parts.append("Wayback releases: " + " | ".join(date_tokens))

        zoom = meta.get("zoom")
        if zoom is not None:
            parts.append(f"z{zoom}")

    parts.append(
        "Note: Wayback release dates can slightly lag Sentinel-2 capture dates; "
        "cross-check both and Google Earth when borderline."
    )
    return " — ".join(parts)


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
    """Load an annotator's label CSV if it exists, or return an empty DataFrame.

    Backwards-compatible with legacy 11-column CSVs missing `quality_flags`
    (automatically populates `quality_flags = ""`).
    """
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
            "quality_flags": str,
            "notes": str,
            "annotator": str,
            "timestamp_utc": str,
        },
        keep_default_na=False,
    )
    if "quality_flags" not in df.columns:
        df["quality_flags"] = ""

    missing = [col for col in LABEL_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(
            f"Label CSV {path} is missing required columns: {', '.join(missing)}"
        )

    df = df.loc[:, list(LABEL_COLUMNS)].copy()
    if not df.empty:
        df["pair_id"] = df["pair_id"].astype(str)
        df["quality_flags"] = df["quality_flags"].fillna("").astype(str).str.strip()
        df["notes"] = df["notes"].fillna("").astype(str)
        df = df.drop_duplicates(subset=["pair_id"], keep="last").reset_index(drop=True)
    return df


def save_labels_atomic(labels_df: pd.DataFrame, label_path: str | Path) -> Path:
    """Atomically write labels DataFrame to CSV via temp file + fsync + os.replace."""
    path = Path(label_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    working = labels_df.copy()
    if "quality_flags" not in working.columns and all(
        col in working.columns for col in LEGACY_LABEL_COLUMNS
    ):
        working["quality_flags"] = ""

    missing = [col for col in LABEL_COLUMNS if col not in working.columns]
    if missing:
        raise ValueError(
            f"Cannot save labels; missing required columns: {', '.join(missing)}"
        )

    out_df = working.loc[:, list(LABEL_COLUMNS)].copy()
    if not out_df.empty:
        out_df["pair_id"] = out_df["pair_id"].astype(str)
        out_df["quality_flags"] = (
            out_df["quality_flags"].fillna("").astype(str).str.strip()
        )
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
    quality_flags: Sequence[str] | Iterable[str] | str | None = None,
) -> pd.DataFrame:
    """Upsert a single human label and optional quality flags by pair_id atomically."""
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
    serialized_flags = serialize_quality_flags(quality_flags)

    record: dict[str, Any] = {
        "pair_id": pair_id,
        "lake_id": str(candidate_row["lake_id"]),
        "split": str(candidate_row["split"]),
        "t1_year": int(candidate_row["t1_year"]),
        "t2_year": int(candidate_row["t2_year"]),
        "t3_year": int(candidate_row["t3_year"]),
        "auto_class": str(candidate_row["auto_class"]),
        "human_label": human_label,
        "quality_flags": serialized_flags,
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


def filter_assigned_candidates(
    candidates_df: pd.DataFrame,
    annotator: str,
) -> pd.DataFrame:
    """Keep all test lakes plus only the active annotator's assigned Chennai train lakes.

    Unknown/synthetic ``lake_id`` values outside ``ALL_ASSIGNED_TRAIN_LAKES`` are kept
    untouched so synthetic unit-test fixtures behave transparently.
    """
    assigned_train = ANNOTATOR_ASSIGNED_TRAIN_LAKES.get(annotator)
    if assigned_train is None or candidates_df.empty:
        return candidates_df.copy()

    splits = candidates_df["split"].astype(str)
    lakes = candidates_df["lake_id"].astype(str)
    is_test = splits == "test"
    is_unknown_lake = ~lakes.isin(ALL_ASSIGNED_TRAIN_LAKES)
    is_my_train = (splits == "train") & lakes.isin(assigned_train)
    return candidates_df.loc[is_test | is_unknown_lake | is_my_train].copy()


def filter_candidates(
    candidates_df: pd.DataFrame,
    labels_df: pd.DataFrame,
    *,
    unlabelled_only: bool = True,
    split: str = "all",
    lake_id: str = "all",
    auto_class: str = "all",
    flagged_only: bool = False,
    annotator: str | None = None,
    assigned_only: bool = False,
    sort_by_score_desc: bool = True,
) -> pd.DataFrame:
    """Filter candidate patches for the active annotator and sort deterministically."""
    df = candidates_df.copy()

    if assigned_only and annotator:
        df = filter_assigned_candidates(df, annotator)

    if flagged_only:
        if labels_df.empty or "quality_flags" not in labels_df.columns:
            flagged_ids: set[str] = set()
        else:
            dedup = labels_df.drop_duplicates(subset=["pair_id"], keep="last")
            flagged_ids = {
                str(pid)
                for pid, raw_flags in zip(dedup["pair_id"], dedup["quality_flags"])
                if parse_quality_flags(raw_flags)
            }
        df = df.loc[df["pair_id"].astype(str).isin(flagged_ids)]
    elif unlabelled_only and not labels_df.empty:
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
    """Compute progress, class counts, and flag counts for the active annotator only."""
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
    flag_counts: dict[str, int] = {flag_id: 0 for flag_id in VALID_QUALITY_FLAGS}
    flagged_count = 0

    if not matched.empty:
        counts = matched["human_label"].astype(str).value_counts()
        for lbl in VALID_HUMAN_LABELS:
            class_counts[lbl] = int(counts.get(lbl, 0))

        if "quality_flags" in matched.columns:
            for raw_flags in matched["quality_flags"]:
                parsed = parse_quality_flags(raw_flags)
                if parsed:
                    flagged_count += 1
                    for flag_id in parsed:
                        if flag_id in flag_counts:
                            flag_counts[flag_id] += 1

    progress_frac = (labelled / total) if total > 0 else 0.0
    return {
        "total_candidates": total,
        "labelled_count": labelled,
        "unlabelled_count": max(0, total - labelled),
        "progress_frac": progress_frac,
        "class_counts": class_counts,
        "flagged_count": flagged_count,
        "flag_counts": flag_counts,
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

    @st.cache_data(show_spinner=False, max_entries=128)
    def _cached_render_highres_strip(
        pair_id: str,
        boundaries_dir_str: str,
        view_mode: str,
        show_overlays: bool,
        high_detail: bool,
        reference_layers: tuple[str, ...],
        boundaries_mtime_ns: int,
        _candidate_row: dict[str, Any],
    ) -> tuple[bytes, dict[str, Any]]:
        from src.data import highres_imagery

        return highres_imagery.render_highres_strip(
            _candidate_row,
            boundaries_dir_str,
            view_mode=view_mode,
            show_overlays=show_overlays,
            high_detail=high_detail,
            reference_layers=reference_layers,
        )

    @st.cache_data(show_spinner=False, max_entries=128)
    def _cached_render_false_color_strip(
        pair_id: str,
        array_path_str: str,
        _candidate_row: dict[str, Any],
    ) -> bytes | None:
        from src.data import highres_imagery

        return highres_imagery.render_sentinel2_false_color_strip(
            array_path_str,
            _candidate_row,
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

    # Per-annotator lake assignment scope (full defaults True; pilot defaults False)
    assigned_key = f"verify_assigned_only_{active_run_name}"
    assigned_only = st.sidebar.checkbox(
        "My assigned lakes only",
        value=(active_run_name == "full"),
        key=assigned_key,
        help=(
            "Keep all 92 held-out Guntur test patches plus only your assigned half of "
            "the 23 Chennai train lakes (annotator_a: 12 lakes / 230 train; "
            "annotator_b: 11 lakes / 224 train)."
        ),
    )

    active_candidates_df = (
        filter_assigned_candidates(candidates_df, annotator)
        if assigned_only
        else candidates_df
    )

    # Sidebar progress & class-count summary for the active annotator ONLY
    summary = compute_label_summary(active_candidates_df, labels_df)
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

    st.sidebar.markdown(f"**Flagged Issues ({summary['flagged_count']} patches)**")
    flag_count_lines = [
        f"- `{flag_id}`: {summary['flag_counts'][flag_id]}"
        for flag_id in VALID_QUALITY_FLAGS
    ]
    st.sidebar.markdown("\n".join(flag_count_lines))

    # Sidebar filters
    st.sidebar.divider()
    st.sidebar.subheader("Filters")
    unlabelled_only = st.sidebar.checkbox(
        "Unlabelled only",
        value=True,
        key="verify_unlabelled_only",
    )
    flagged_only = st.sidebar.checkbox(
        "Flagged issues only",
        value=False,
        key="verify_flagged_only",
        help=(
            "Show patches you have saved with one or more boundary/quality flags "
            "(overrides 'Unlabelled only')."
        ),
    )
    split_filter = st.sidebar.selectbox(
        "Split",
        options=["all", "train", "test"],
        index=0,
        key="verify_split_filter",
    )

    lake_subset_df = (
        active_candidates_df
        if split_filter == "all"
        else active_candidates_df.loc[
            active_candidates_df["split"].astype(str) == split_filter
        ]
    )
    lake_options = _build_unique_options(lake_subset_df["lake_id"].tolist())
    lake_filter = st.sidebar.selectbox(
        "Lake ID",
        options=lake_options,
        index=0,
        key="verify_lake_filter",
    )

    auto_class_options = _build_unique_options(
        active_candidates_df["auto_class"].tolist()
    )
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
        flagged_only=flagged_only,
        annotator=annotator,
        assigned_only=assigned_only,
        sort_by_score_desc=sort_by_score_desc,
    )

    filter_signature = (
        str(candidates_path),
        annotator,
        assigned_only,
        unlabelled_only,
        flagged_only,
        split_filter,
        lake_filter,
        auto_class_filter,
        sort_by_score_desc,
    )
    if st.session_state.get("verify_filter_sig") != filter_signature:
        st.session_state["verify_filter_sig"] = filter_signature
        st.session_state["verify_cursor"] = 0

    flash_warning = st.session_state.pop("verify_flash_warning", None)
    if flash_warning:
        st.warning(str(flash_warning))

    total_filtered = len(filtered_df)
    if total_filtered == 0:
        if flagged_only:
            st.info(f"No patches flagged by `{annotator}` match the active filters.")
        elif unlabelled_only and summary["total_candidates"] > 0:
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
    row_dict = row.to_dict()
    pair_id = str(row["pair_id"])
    split_val = str(row["split"])

    # Look up ONLY this annotator's prior label/flags/notes for this pair_id
    existing_label = ""
    existing_notes = ""
    existing_flags: list[str] = []
    if not labels_df.empty:
        match = labels_df.loc[labels_df["pair_id"].astype(str) == pair_id]
        if not match.empty:
            last_saved = match.iloc[-1]
            existing_label = str(last_saved["human_label"])
            existing_notes = str(last_saved["notes"])
            existing_flags = parse_quality_flags(last_saved.get("quality_flags", ""))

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
            "active — the other annotator's labels, notes, and flags are never loaded "
            "or displayed."
        )

    if existing_label:
        flag_suffix = (
            f" | Flags: `{', '.join(existing_flags)}`" if existing_flags else ""
        )
        st.caption(
            f"Your saved label for this patch ({annotator}): `{existing_label}`{flag_suffix}"
        )

    # Concise metric chips
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("NDWI loss", format_metric_pct(row["ndwi_loss_frac"]))
    c2.metric("NDVI gain", format_metric_pct(row["ndvi_gain_frac"]))
    c3.metric("OB gain", format_metric_pct(row["ob_gain_frac"]))
    c4.metric("DW built", format_metric_pct(row["dw_built_gain_frac"]))
    c5.metric("DW bare->water", format_metric_pct(row["dw_bare_t2_water_t3_frac"]))

    # FEATURE A: High-Res Historical Imagery (Esri World Imagery Wayback) ABOVE Sentinel-2
    st.markdown("#### High-Res Historical Imagery (Esri World Imagery Wayback)")
    hr_col_mode, hr_col_overlay, hr_col_hd, hr_col_enable = st.columns(
        [2.8, 1.3, 1.1, 1.3], vertical_alignment="bottom"
    )
    with hr_col_mode:
        selected_view_mode = st.segmented_control(
            "High-res view mode",
            options=[code for code, _ in HIGHRES_VIEW_MODES],
            default="tight",
            required=True,
            format_func=lambda code: HIGHRES_VIEW_MODE_LABELS[code],
            key="highres_view_mode",
        )
        view_mode = (
            selected_view_mode
            if selected_view_mode in HIGHRES_VIEW_MODE_LABELS
            else "tight"
        )
    with hr_col_overlay:
        show_overlays = st.checkbox(
            "Show lake boundary & patch box",
            value=True,
            key="highres_show_overlays",
        )
    with hr_col_hd:
        ultra_hd = st.checkbox(
            "Ultra-HD (Zoom 17, slower)",
            value=False,
            key="highres_ultra_hd",
            help="Default Zoom 16 loads ~3x faster. Enable Zoom 17 for maximum detail on tricky patches.",
        )
    with hr_col_enable:
        enable_highres = st.checkbox(
            "Enable High-Res Wayback imagery",
            value=not is_highres_disabled_by_env(),
            key="highres_enabled",
        )

    # One-click boundary comparison. Cyan is always the refined 10 m core_lake.
    ref_col_osm, ref_col_jrc = st.columns(2)
    with ref_col_osm:
        show_osm = st.checkbox(
            "Compare: smooth OSM shoreline (pink)",
            value=False,
            key="highres_show_osm",
            disabled=not show_overlays,
        )
    with ref_col_jrc:
        show_jrc = st.checkbox(
            "Compare: historical 30 m JRC extent (purple)",
            value=False,
            key="highres_show_jrc",
            disabled=not show_overlays,
            help="Blocky 30 m Landsat reference only. It is no longer part of the lake boundary.",
        )
    reference_layers = tuple(
        layer
        for layer, enabled in (("osm_lake", show_osm), ("jrc_historical", show_jrc))
        if enabled and show_overlays
    )

    if enable_highres:
        try:
            from src.data import highres_imagery

            boundaries_dir = highres_imagery.resolve_boundaries_dir(active_run_name)
            if boundaries_dir is None:
                st.warning(
                    "Lake boundary GeoPackage not found for High-Res Wayback overlay. "
                    "Continuing with Sentinel-2 preview below."
                )
            else:
                gpkg_path = boundaries_dir / "lakes_boundaries.gpkg"
                highres_png, highres_meta = _cached_render_highres_strip(
                    pair_id,
                    str(boundaries_dir),
                    view_mode,
                    show_overlays,
                    ultra_hd,
                    reference_layers,
                    gpkg_path.stat().st_mtime_ns if gpkg_path.is_file() else 0,
                    row_dict,
                )
                st.image(
                    highres_png,
                    caption=format_highres_caption(highres_meta, view_mode),
                    width="stretch",
                    alt=(
                        f"High-resolution Esri Wayback imagery for {row['lake_name']} "
                        f"({HIGHRES_VIEW_MODE_LABELS.get(view_mode, view_mode)})"
                    ),
                )
                failed_tiles = (
                    int(highres_meta.get("failed_tiles", 0))
                    if isinstance(highres_meta, Mapping)
                    else 0
                )
                missing_layers = [
                    layer
                    for layer in reference_layers
                    if layer not in highres_meta.get("reference_layers", reference_layers)
                ]
                if missing_layers:
                    st.caption(f"Not available for this run: `{', '.join(missing_layers)}`.")
                if failed_tiles > 0:
                    total_tiles = highres_meta.get("tiles_total", failed_tiles)
                    st.warning(
                        f"{failed_tiles} of {total_tiles} Wayback tile(s) could not be "
                        "fetched; fallback tiles are shown where unavailable."
                    )

                # Background prefetch next 3 patches so clicking feels instant
                if (not is_highres_disabled_by_env()) and (cursor + 1 < total_filtered):
                    next_rows = [
                        filtered_df.iloc[i].to_dict()
                        for i in range(cursor + 1, min(cursor + 4, total_filtered))
                    ]
                    highres_imagery.prefetch_highres_patches(
                        next_rows,
                        boundaries_dir,
                        view_mode=view_mode,
                        show_overlays=show_overlays,
                        high_detail=ultra_hd,
                    )
        except Exception as exc:
            st.warning(
                f"High-Res Wayback imagery unavailable ({exc}). "
                "Continuing with Sentinel-2 preview below."
            )
    else:
        st.caption(
            "High-Res Wayback imagery is disabled (offline mode). "
            "Check 'Enable High-Res Wayback imagery' above to load sub-meter imagery."
        )

    # Sentinel-2 10 m Preview Section (directly BELOW High-Res)
    st.markdown("#### Sentinel-2 10 m Preview (RGB + NDWI Diff)")
    preview_file = resolve_preview_path(
        str(row["preview_path"]),
        candidates_csv_path=candidates_path,
    )
    if preview_file.is_file():
        st.image(
            preview_file.read_bytes(),
            caption=f"{pair_id} — {preview_file.name}",
            width="stretch",
            alt=(
                f"Sentinel-2 four-panel preview for {row['lake_name']} "
                f"({int(row['t1_year'])} to {int(row['t2_year'])})"
            ),
        )
    else:
        st.warning(f"Preview image not found: `{row['preview_path']}`")

    show_false_color = st.checkbox(
        "Show Sentinel-2 False-Color NIR (weeds = bright red)",
        value=False,
        key="s2_show_false_color",
    )
    if show_false_color:
        try:
            fc_png = _cached_render_false_color_strip(
                pair_id,
                str(row["array_path"]),
                row_dict,
            )
            if fc_png is not None:
                st.image(
                    fc_png,
                    caption=(
                        f"{pair_id} — Sentinel-2 False-Color NIR (B8-B4-B3; "
                        "weeds/vegetation glow bright red, open water appears dark)"
                    ),
                    width="stretch",
                    alt=(
                        f"Sentinel-2 false-color NIR strip for {row['lake_name']} "
                        f"({int(row['t1_year'])} to {int(row['t2_year'])})"
                    ),
                )
            else:
                st.caption("False-color NIR requires local .npz arrays (optional).")
        except Exception as exc:
            st.warning(f"Sentinel-2 False-Color NIR unavailable ({exc}).")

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

    # FEATURE B: Structured Boundary & Quality Issue Flags (2-column grid above 5 label buttons)
    st.markdown("#### Boundary & Quality Issue Flags (optional)")
    existing_flag_set = set(existing_flags)
    selected_flags: list[str] = []
    flag_cols = st.columns(2)
    for idx, (flag_id, flag_label) in enumerate(QUALITY_FLAG_SPECS):
        flag_key = f"flag_{annotator}_{active_run_name}_{pair_id}_{flag_id}"
        if flag_cols[idx % 2].checkbox(
            flag_label,
            value=(flag_id in existing_flag_set),
            key=flag_key,
        ):
            selected_flags.append(flag_id)

    # 5 large 1-click label buttons in a row + prominent Flag & Discard action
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

    flag_discard_clicked = st.button(
        "Flag & Discard",
        key="label_btn_flag_and_discard",
        type="primary",
        width="stretch",
        help=(
            "Save any checked boundary/quality issue flags above and mark this "
            "patch as 'discard' in one click."
        ),
    )
    if flag_discard_clicked:
        clicked_label = DISCARD_LABEL
        if not selected_flags:
            st.session_state["verify_flash_warning"] = (
                "Patch was saved as 'discard' with no quality flags checked. "
                "Uncheck 'Unlabelled only' (or use Previous) if you meant to add a flag."
            )

    if clicked_label is not None:
        upsert_label(
            label_path=label_path,
            candidate_row=row_dict,
            human_label=clicked_label,
            annotator=annotator,
            notes=notes_value,
            quality_flags=selected_flags,
        )
        if (not unlabelled_only or flagged_only) and cursor < total_filtered - 1:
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
