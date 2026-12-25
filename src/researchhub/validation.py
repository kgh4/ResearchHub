"""Fail-fast integrity checks for the prepared CiteULike-a dataset."""

import math
from dataclasses import dataclass
from numbers import Integral, Real

import pandas as pd

from researchhub.data import ResearchData


class DataValidationError(Exception):
    """Raised when a dataset integrity requirement is not met."""


@dataclass(frozen=True)
class ExpectedCounts:
    """Expected dataset sizes; configurable for small synthetic unit fixtures."""

    papers: int = 16_980
    users: int = 5_551
    interactions: int = 204_986
    paper_id_min: int = 0
    paper_id_max: int = 16_979


EXPECTED_COUNTS = ExpectedCounts()


def _is_non_negative_integer(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, Integral):
        return value >= 0
    if isinstance(value, Real):
        return math.isfinite(value) and value >= 0 and value % 1 == 0
    return False


def _require_identifier_values(
    frame: pd.DataFrame, column: str, label: str
) -> None:
    for row_index, value in frame[column].items():
        if pd.isna(value):
            raise DataValidationError(f"{label} contains missing {column} values.")
        if not _is_non_negative_integer(value):
            raise DataValidationError(
                f"{label} {column} values must be non-negative integers; "
                f"found {value!r} at row {row_index}."
            )


def validate_data(
    data: ResearchData, expected: ExpectedCounts = EXPECTED_COUNTS
) -> None:
    """Check IDs, expected counts, unique pairs, and paper references."""
    _require_identifier_values(data.papers, "paper_id", "papers.csv")
    if data.papers["paper_id"].duplicated().any():
        raise DataValidationError("papers.csv contains duplicate paper_id values.")

    splits = {
        "train": data.train,
        "val": data.val,
        "test": data.test,
    }
    for split_name, frame in splits.items():
        _require_identifier_values(frame, "user_id", f"{split_name}.csv")
        _require_identifier_values(frame, "paper_id", f"{split_name}.csv")

    _require_identifier_values(data.tags, "paper_id", "tags.csv")
    _require_identifier_values(data.citations, "paper_id", "citations.csv")
    _require_identifier_values(
        data.citations, "linked_paper_id", "citations.csv"
    )

    paper_count = data.papers["paper_id"].nunique()
    if paper_count != expected.papers:
        raise DataValidationError(
            f"Expected {expected.papers:,} unique papers; found {paper_count:,}."
        )

    expected_paper_ids = set(
        range(expected.paper_id_min, expected.paper_id_max + 1)
    )
    observed_paper_ids = set(data.papers["paper_id"])
    if observed_paper_ids != expected_paper_ids:
        raise DataValidationError(
            "papers.csv paper_id values must cover every ID from "
            f"{expected.paper_id_min} through {expected.paper_id_max}."
        )

    all_interactions = pd.concat(
        [
            frame.assign(_split=split_name)
            for split_name, frame in splits.items()
        ],
        ignore_index=True,
    )
    interaction_count = len(all_interactions)
    if interaction_count != expected.interactions:
        raise DataValidationError(
            f"Expected {expected.interactions:,} interactions across train/val/test; "
            f"found {interaction_count:,}."
        )

    unique_users = set()
    for frame in splits.values():
        unique_users.update(frame["user_id"])
    user_count = len(unique_users)
    if user_count != expected.users:
        raise DataValidationError(
            f"Expected {expected.users:,} unique users across train/val/test; "
            f"found {user_count:,}."
        )

    repeated = all_interactions.duplicated(
        subset=["user_id", "paper_id"], keep=False
    )
    if repeated.any():
        first = all_interactions.loc[repeated].iloc[0]
        pair = (first["user_id"], first["paper_id"])
        duplicate_splits = sorted(
            all_interactions.loc[
                (all_interactions["user_id"] == pair[0])
                & (all_interactions["paper_id"] == pair[1]),
                "_split",
            ].unique()
        )
        raise DataValidationError(
            f"Interaction pair {pair} is repeated in: {', '.join(duplicate_splits)}."
        )

    known_papers = set(data.papers["paper_id"])
    references = {
        "train.csv": data.train["paper_id"],
        "val.csv": data.val["paper_id"],
        "test.csv": data.test["paper_id"],
        "tags.csv": data.tags["paper_id"],
        "citations.csv paper_id": data.citations["paper_id"],
        "citations.csv linked_paper_id": data.citations["linked_paper_id"],
    }
    for source, paper_ids in references.items():
        unknown = set(paper_ids.dropna()) - known_papers
        if unknown:
            example = sorted(unknown, key=str)[0]
            raise DataValidationError(
                f"{source} references paper_id {example!r}, which is absent "
                "from papers.csv."
            )
