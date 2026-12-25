"""Configuration and input schemas for ResearchHub data."""

import os
from pathlib import Path
from typing import Final

DATA_DIR_ENV: Final = "RESEARCHHUB_DATA_DIR"

REQUIRED_COLUMNS: Final[dict[str, tuple[str, ...]]] = {
    "papers.csv": ("paper_id", "title", "abstract", "text_clean"),
    "train.csv": ("user_id", "paper_id"),
    "val.csv": ("user_id", "paper_id"),
    "test.csv": ("user_id", "paper_id"),
    "tags.csv": ("paper_id", "tag"),
    "citations.csv": ("paper_id", "linked_paper_id"),
}


def resolve_data_dir(data_dir: Path | str | None = None) -> Path:
    """Return the data directory, requiring an explicit path or environment value."""
    if data_dir is not None:
        return Path(data_dir).expanduser()

    configured_dir = os.environ.get(DATA_DIR_ENV)
    if not configured_dir:
        raise ValueError(
            f"Set {DATA_DIR_ENV} to the folder containing the prepared dataset files."
        )
    return Path(configured_dir).expanduser()
