ResearchHub: instructions for GitHub Copilot

You are helping me build ResearchHub, a research paper recommendation system for a university Machine Learning project, using the CiteULike-a dataset. If docs/ contains the assignment PDF, read it first. It overrides this file if they conflict; tell me when they do.

Rules
Work one phase at a time. At the end of each phase, list the files you created, the commands to run, the results you actually observed and any open problems. Then stop and wait for my approval.
Never invent metrics, results or references. If you have not run something, say so.
Ask me before changing the data format, the split, the metrics or the tech stack.
Keep code modular and readable, with type hints, docstrings, fixed random seeds and pytest tests.
Stack

Python, pandas, NumPy, SciPy, scikit-learn, implicit (ALS or BPR), FastAPI, SQLite, and a simple HTML/JS or React frontend. Pin versions in requirements.txt.

Data: prepared by me, outside this repo

I do the data exploration, cleaning and splitting myself. Do not download, re-clean, re-split or modify the data. Read it from the folder given by the environment variable RESEARCHHUB_DATA_DIR. All IDs are 0-based.

File	Columns
papers.csv	paper_id, title, abstract, text_clean
train.csv, val.csv, test.csv	user_id, paper_id
tags.csv	paper_id, tag
citations.csv	paper_id, linked_paper_id

First write scripts/validate_data.py. It must check: files and columns exist; 16,980 unique papers; 5,551 users; 204,986 interactions across the three splits; no pair repeated within or across splits; every paper_id exists in papers.csv. If a check fails, report it and stop. Do not fix the data silently. For unit tests, use a tiny synthetic fixture that is clearly labelled as fake.

The dataset has no authors and no dates. Do not add author filters, author explanations or trend features.

Phases

1. Setup: repo structure (src/, scripts/, tests/, app/, artifacts/, docs/), requirements.txt, config, data loader and validator.

2. Models and evaluation:

Random, Most Popular, TF-IDF content-based, item-KNN, implicit matrix factorization and hybrid (score blending or rank fusion). Sentence embeddings are optional.
Never recommend papers already in the user's known history (train and val at test time).
Tune on validation only. Use test once for the final comparison.
Precision, Recall, NDCG, MAP at 10 and MRR; coverage, intra-list diversity, novelty, response time, throughput, memory, and scalability at 25%, 50% and 100% of the data.
Run content-based with and without tags, because tags may leak test information.
Save results to artifacts/metrics.json with a script that regenerates them.

3. Explainability and advanced strategies:

Readable explanations from shared terms or tags, the most similar saved paper, similar researchers' libraries and citation links. Never show only a score.
Cold start: pick topics or papers, with popularity fallback. Evaluate with 0, 1, 3 and 5 known papers.
Diversity: MMR re-ranking, tuned on validation, with a plot of NDCG@10 against diversity.

4. API and app:

SQLite for users, papers, saved papers, tags and interests.
Endpoints for register and log in (simple, but hash passwords), profile, view and edit interests, add and remove saved papers, search and filter by title, keyword and topic, and Top-10 recommendations with explanations.
Frontend screens for all of these, plus a switch between the recommendation modes.
Load precomputed models at startup.

5. Deliverables: README with exact setup and run commands, end-to-end reproducibility check, report outline filled only with measured results, references, slide outline and 4 demo personas (heavy reader, new user, niche topic, diversity on/off).

Start with Phase 1 only.