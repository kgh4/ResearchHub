"""Loading of the externally prepared ResearchHub dataset."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from researchhub.config import REQUIRED_COLUMNS, resolve_data_dir


class DataLoadError(Exception):
    """Raised when a required input file cannot be loaded as specified."""


@dataclass(frozen=True)
class ResearchData:
    """The prepared paper metadata, interaction splits, tags, and citations."""

    papers: pd.DataFrame
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    tags: pd.DataFrame
    citations: pd.DataFrame


def _read_csv(data_dir: Path, filename: str) -> pd.DataFrame:
    """Read one required CSV and verify that its required columns are present."""
    path = data_dir / filename
    if not path.is_file():
        raise DataLoadError(f"Required data file not found: {path}")

    try:
        frame = pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError) as exc:
        raise DataLoadError(f"Could not read {path}: {exc}") from exc

    missing_columns = sorted(set(REQUIRED_COLUMNS[filename]) - set(frame.columns))
    if missing_columns:
        raise DataLoadError(
            f"{filename} is missing required columns: {', '.join(missing_columns)}"
        )
    return frame


def load_data(data_dir: Path | str | None = None) -> ResearchData:
    """Load all required CSV files without changing or cleaning their contents."""
    try:
        resolved_dir = resolve_data_dir(data_dir)
    except ValueError as exc:
        raise DataLoadError(str(exc)) from exc

    frames = {
        filename: _read_csv(resolved_dir, filename)
        for filename in REQUIRED_COLUMNS
    }
    return ResearchData(
        papers=frames["papers.csv"],
        train=frames["train.csv"],
        val=frames["val.csv"],
        test=frames["test.csv"],
        tags=frames["tags.csv"],
        citations=frames["citations.csv"],
    )
