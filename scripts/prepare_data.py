"""Turn raw CiteULike-a files into the six CSVs ResearchHub expects.

Usage: python prepare_data.py <raw_folder> <output_folder>
Needs: pandas, scikit-learn
"""
import random
import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

SEED = 42
TEST_SHARE, VAL_SHARE = 0.2, 0.1


def read_lists(path: Path) -> list[list[int]]:
    """Read lines of the form '<count> id id ...' (line number = 0-based key)."""
    rows = []
    for line in path.read_text().splitlines():
        values = [int(v) for v in line.split()]
        assert not values or values[0] == len(values) - 1, f"bad line in {path.name}"
        rows.append(values[1:])
    return rows


def clean(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return " ".join(w for w in words if len(w) > 1 and w not in ENGLISH_STOP_WORDS)


def main(raw: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(raw / "raw-data.csv", encoding="utf-8", encoding_errors="replace")
    papers = pd.DataFrame({
        "paper_id": data["doc.id"] - 1,  # CSV is 1-based, .dat files are 0-based
        "title": data["raw.title"].fillna(data["title"]).fillna(""),
        "abstract": data["raw.abstract"].fillna(""),
    })
    papers["text_clean"] = (papers["title"] + " " + papers["abstract"]).map(clean)
    papers.to_csv(out / "papers.csv", index=False)

    rng = random.Random(SEED)
    splits = {"train": [], "val": [], "test": []}
    users = read_lists(raw / "users.dat")
    for user_id, items in enumerate(users):
        items = sorted(set(items))
        rng.shuffle(items)
        n_test = max(1, round(len(items) * TEST_SHARE))
        n_val = max(1, round(len(items) * VAL_SHARE))
        parts = {"test": items[:n_test], "val": items[n_test:n_test + n_val],
                 "train": items[n_test + n_val:]}
        for name, ids in parts.items():
            splits[name] += [(user_id, p) for p in ids]
    for name, rows in splits.items():
        pd.DataFrame(rows, columns=["user_id", "paper_id"]).to_csv(out / f"{name}.csv", index=False)

    names = (raw / "tags.dat").read_text(encoding="utf-8", errors="replace").split("\n")
    tags = pd.DataFrame(
        [(p, names[t].strip().lower()) for p, ids in enumerate(read_lists(raw / "item-tag.dat")) for t in ids],
        columns=["paper_id", "tag"],
    )
    # pandas would read these words back as missing values
    tags = tags[~tags["tag"].isin(["", "nan", "null", "none", "n/a", "na"])].drop_duplicates()
    tags.to_csv(out / "tags.csv", index=False)

    links = pd.DataFrame(
        [(p, q) for p, ids in enumerate(read_lists(raw / "citations.dat")) for q in ids],
        columns=["paper_id", "linked_paper_id"],
    ).drop_duplicates()
    links.to_csv(out / "citations.csv", index=False)

    print(f"papers={len(papers)} users={len(users)}")
    print({name: len(rows) for name, rows in splits.items()},
          "total", sum(map(len, splits.values())))
    print(f"tags={len(tags)} links={len(links)} empty_abstracts={(papers['abstract'] == '').sum()} "
          f"duplicate_titles={papers['title'].str.lower().duplicated().sum()}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
