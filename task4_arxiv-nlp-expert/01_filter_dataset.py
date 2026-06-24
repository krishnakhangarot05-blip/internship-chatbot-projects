"""
Step 1: Filter the arXiv Kaggle dataset down to a CS/NLP subset.

Input : arxiv-metadata-oai-snapshot.json  (the full Kaggle dump, ~4.5GB)
Output: arxiv_cs_cl_filtered.json          (a much smaller file containing
                                             only NLP/LLM-related papers)

WHY WE DO IT THIS WAY (concepts):
- The file is JSON-Lines format: one JSON object per line, NOT one big
  JSON array. That's why we loop over lines with a plain `for line in f`
  instead of json.load(f) — loading the whole 4.5GB file into memory
  with json.load() would likely crash or freeze your machine.
- cs.CL = "Computation and Language" on arXiv. This is literally the
  NLP category, so filtering on it gives us a clean, relevant subset
  without needing fragile keyword matching.
- We only keep the fields we'll actually use downstream (title, abstract,
  authors, categories, date, id) so the output file stays small and fast
  to load in later steps.
"""

import json
import random
from datetime import datetime

INPUT_FILE = "data/arxiv-metadata-oai-snapshot.json"
OUTPUT_FILE = "data/arxiv_cs_cl_filtered.json"

# "Computation and Language" -- arXiv's NLP category.
TARGET_CATEGORY = "cs.CL"

# Only keep papers from this year onward. Bumped to 2023 to focus on the
# most recent NLP/LLM research and shrink the subset further.
MIN_YEAR = 2023

# Hard cap on how many papers we keep. If more than this match the
# filters above, we randomly sample down to this number. Keeps embedding
# (Step 2) fast and keeps the vector store small enough to work with
# comfortably on a normal laptop.
MAX_PAPERS = 5000
RANDOM_SEED = 42  # fixed seed so the sample is reproducible if you rerun


def parse_year(update_date_str):
    """update_date looks like '2023-07-14'. Returns the year as an int,
    or None if the date is missing/malformed."""
    try:
        return datetime.strptime(update_date_str, "%Y-%m-%d").year
    except (ValueError, TypeError):
        return None


def main():
    kept = []
    total_lines = 0

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            total_lines += 1
            if total_lines % 200000 == 0:
                print(f"  scanned {total_lines:,} papers, kept {len(kept):,} so far...")

            try:
                paper = json.loads(line)
            except json.JSONDecodeError:
                # Skip any malformed line rather than crashing the whole run.
                continue

            categories = paper.get("categories", "") or ""
            if TARGET_CATEGORY not in categories:
                continue

            year = parse_year(paper.get("update_date"))
            if year is None or year < MIN_YEAR:
                continue

            kept.append({
                "id": paper.get("id"),
                "title": (paper.get("title") or "").strip().replace("\n", " "),
                "abstract": (paper.get("abstract") or "").strip().replace("\n", " "),
                "authors": paper.get("authors"),
                "categories": categories,
                "update_date": paper.get("update_date"),
            })

    print(f"\nDone. Scanned {total_lines:,} total papers in the raw dump.")
    print(f"Matched {len(kept):,} papers in category '{TARGET_CATEGORY}' from {MIN_YEAR} onward.")

    if len(kept) > MAX_PAPERS:
        random.seed(RANDOM_SEED)
        kept = random.sample(kept, MAX_PAPERS)
        print(f"Randomly sampled down to {MAX_PAPERS:,} papers.")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)

    print(f"Saved filtered subset to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
