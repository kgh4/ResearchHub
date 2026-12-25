"""Tests for validation using small, explicitly fake CiteULike-like data."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from researchhub.data import DataLoadError, load_data
from researchhub.validation import (
    DataValidationError,
    ExpectedCounts,
    validate_data,
)

FAKE_EXPECTED_COUNTS = ExpectedCounts(
    papers=3,
    users=2,
    interactions=3,
    paper_id_min=0,
    paper_id_max=2,
)

IDENTIFIER_FIELDS = [
    ("papers", "paper_id"),
    ("train", "user_id"),
    ("train", "paper_id"),
    ("val", "user_id"),
    ("val", "paper_id"),
    ("test", "user_id"),
    ("test", "paper_id"),
    ("tags", "paper_id"),
    ("citations", "paper_id"),
    ("citations", "linked_paper_id"),
]

EMPTY_FRAME_DEFAULTS = {
    "test": {"user_id": 0, "paper_id": 2},
}


@pytest.fixture
def fake_data_dir(tmp_path: Path) -> Path:
    """Create a tiny fake dataset; it is not real CiteULike data."""
    data_dir = tmp_path / "fake_citeulike_data"
    data_dir.mkdir()
    frames = {
        "papers.csv": pd.DataFrame(
            {
                "paper_id": [0, 1, 2],
                "title": ["Fake paper zero", "Fake paper one", "Fake paper two"],
                "abstract": ["Fake abstract"] * 3,
                "text_clean": ["fake text"] * 3,
            }
        ),
        "train.csv": pd.DataFrame(
            {"user_id": [0, 1], "paper_id": [0, 1]}
        ),
        "val.csv": pd.DataFrame({"user_id": [0], "paper_id": [2]}),
        "test.csv": pd.DataFrame({"user_id": [], "paper_id": []}),
        "tags.csv": pd.DataFrame({"paper_id": [0], "tag": ["fake tag"]}),
        "citations.csv": pd.DataFrame(
            {"paper_id": [0], "linked_paper_id": [1]}
        ),
    }
    for filename, frame in frames.items():
        frame.to_csv(data_dir / filename, index=False)
    return data_dir


def test_loads_and_validates_fake_dataset(fake_data_dir: Path) -> None:
    data = load_data(fake_data_dir)

    validate_data(data, FAKE_EXPECTED_COUNTS)


def test_stops_on_repeated_pair_across_splits(fake_data_dir: Path) -> None:
    pd.DataFrame(
        {"user_id": [0, 1], "paper_id": [0, 1]}
    ).to_csv(fake_data_dir / "train.csv", index=False)
    pd.DataFrame(
        {"user_id": [0, 0], "paper_id": [2, 0]}
    ).to_csv(fake_data_dir / "val.csv", index=False)
    expected = replace(FAKE_EXPECTED_COUNTS, interactions=4)

    with pytest.raises(DataValidationError, match="repeated"):
        validate_data(load_data(fake_data_dir), expected)


def test_stops_on_repeated_pair_within_one_split(fake_data_dir: Path) -> None:
    data = load_data(fake_data_dir)
    train = pd.concat(
        [data.train, pd.DataFrame({"user_id": [0], "paper_id": [0]})],
        ignore_index=True,
    )
    data = replace(data, train=train)
    expected = replace(FAKE_EXPECTED_COUNTS, interactions=4)

    with pytest.raises(DataValidationError, match="repeated in: train"):
        validate_data(data, expected)


def test_stops_when_interaction_references_unknown_paper(
    fake_data_dir: Path,
) -> None:
    pd.DataFrame({"user_id": [0], "paper_id": [99]}).to_csv(
        fake_data_dir / "val.csv", index=False
    )

    with pytest.raises(DataValidationError, match="absent from papers.csv"):
        validate_data(load_data(fake_data_dir), FAKE_EXPECTED_COUNTS)


@pytest.mark.parametrize("count_name", ["papers", "users", "interactions"])
def test_rejects_mismatched_expected_counts(
    fake_data_dir: Path, count_name: str
) -> None:
    data = load_data(fake_data_dir)
    expected = replace(
        FAKE_EXPECTED_COUNTS,
        **{count_name: getattr(FAKE_EXPECTED_COUNTS, count_name) + 1},
    )

    with pytest.raises(DataValidationError, match="Expected"):
        validate_data(data, expected)


def test_stops_on_duplicate_paper_ids(fake_data_dir: Path) -> None:
    data = load_data(fake_data_dir)
    papers = data.papers.copy()
    papers["paper_id"] = [0, 1, 1]

    with pytest.raises(DataValidationError, match="duplicate paper_id"):
        validate_data(replace(data, papers=papers), FAKE_EXPECTED_COUNTS)


def test_stops_when_paper_ids_do_not_cover_expected_range(
    fake_data_dir: Path,
) -> None:
    data = load_data(fake_data_dir)
    papers = data.papers.copy()
    papers["paper_id"] = [0, 1, 3]
    expected = replace(FAKE_EXPECTED_COUNTS, paper_id_max=3)

    with pytest.raises(
        DataValidationError, match="cover every ID from 0 through 3"
    ):
        validate_data(replace(data, papers=papers), expected)


def test_accepts_required_paper_id_range(fake_data_dir: Path) -> None:
    data = load_data(fake_data_dir)
    paper_ids = range(16_980)
    papers = pd.DataFrame(
        {
            "paper_id": paper_ids,
            "title": ["Fake paper"] * 16_980,
            "abstract": ["Fake abstract"] * 16_980,
            "text_clean": ["fake text"] * 16_980,
        }
    )
    expected = ExpectedCounts(papers=16_980, users=2, interactions=3)

    validate_data(replace(data, papers=papers), expected)


@pytest.mark.parametrize(
    ("frame_name", "column"),
    IDENTIFIER_FIELDS,
    ids=[f"{frame}-{column}" for frame, column in IDENTIFIER_FIELDS],
)
def test_rejects_missing_identifier_values(
    fake_data_dir: Path, frame_name: str, column: str
) -> None:
    data = load_data(fake_data_dir)
    frame = getattr(data, frame_name).copy()
    if frame.empty:
        frame.loc[0] = EMPTY_FRAME_DEFAULTS[frame_name]
    frame.loc[frame.index[0], column] = None

    with pytest.raises(DataValidationError, match=f"missing {column}"):
        validate_data(
            replace(data, **{frame_name: frame}), FAKE_EXPECTED_COUNTS
        )


@pytest.mark.parametrize(
    ("frame_name", "column"),
    IDENTIFIER_FIELDS,
    ids=[f"{frame}-{column}" for frame, column in IDENTIFIER_FIELDS],
)
@pytest.mark.parametrize(
    "invalid_id",
    [-1, 0.5, "not-an-id"],
    ids=["negative", "fractional", "non-numeric"],
)
def test_rejects_ids_that_are_not_non_negative_integers(
    fake_data_dir: Path,
    frame_name: str,
    column: str,
    invalid_id: object,
) -> None:
    data = load_data(fake_data_dir)
    frame = getattr(data, frame_name).copy()
    if frame.empty:
        frame.loc[0] = EMPTY_FRAME_DEFAULTS[frame_name]
    frame[column] = frame[column].astype("object")
    frame.loc[frame.index[0], column] = invalid_id

    with pytest.raises(DataValidationError, match="non-negative integers"):
        validate_data(
            replace(data, **{frame_name: frame}), FAKE_EXPECTED_COUNTS
        )


@pytest.mark.parametrize(
    ("frame_name", "column", "source"),
    [
        ("tags", "paper_id", "tags.csv"),
        ("citations", "paper_id", "citations.csv paper_id"),
        ("citations", "linked_paper_id", "citations.csv linked_paper_id"),
    ],
)
def test_rejects_unknown_paper_references_in_tags_and_citations(
    fake_data_dir: Path, frame_name: str, column: str, source: str
) -> None:
    data = load_data(fake_data_dir)
    frame = getattr(data, frame_name).copy()
    frame.loc[frame.index[0], column] = 99

    with pytest.raises(DataValidationError, match=source):
        validate_data(
            replace(data, **{frame_name: frame}), FAKE_EXPECTED_COUNTS
        )


def test_loader_reports_missing_required_column(fake_data_dir: Path) -> None:
    pd.DataFrame({"user_id": [0]}).to_csv(fake_data_dir / "train.csv", index=False)

    with pytest.raises(DataLoadError, match="missing required columns: paper_id"):
        load_data(fake_data_dir)


def test_loader_reports_missing_required_file(fake_data_dir: Path) -> None:
    (fake_data_dir / "citations.csv").unlink()

    with pytest.raises(DataLoadError, match="Required data file not found"):
        load_data(fake_data_dir)
