"""Validate the externally prepared dataset specified by RESEARCHHUB_DATA_DIR."""

import sys

from researchhub.data import DataLoadError, load_data
from researchhub.validation import DataValidationError, validate_data


def main() -> int:
    """Run the dataset checks and return a process exit code."""
    try:
        data = load_data()
        validate_data(data)
    except (DataLoadError, DataValidationError) as exc:
        print(f"Data validation failed: {exc}", file=sys.stderr)
        return 1

    print("Data validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
