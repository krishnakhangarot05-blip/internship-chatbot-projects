"""
Step 2: Build a vector index over our filtered NLP papers.

We use SentenceTransformers to turn each paper's title+abstract into an
embedding (a list of numbers capturing its meaning), then store those
embeddings in ChromaDB so we can later search "find papers similar in
meaning to X" instead of just keyword matching.
"""

import json
import chromadb
from sentence_transformers import SentenceTransformer

INPUT_FILE = "data/arxiv_cs_cl_filtered.json"
CHROMA_DIR = "data/chroma_db"
COLLECTION_NAME = "arxiv_cs_cl"

# Small, fast, CPU-friendly embedding model. 384-dimensional vectors.
# Downloads automatically the first time (~80MB), then cached locally.
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

BATCH_SIZE = 64  # how many papers we embed at once


def main():
    print("Loading filtered papers...")
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        papers = json.load(f)
    print(f"Loaded {len(papers):,} papers.")

    print(f"Loading embedding model '{EMBEDDING_MODEL_NAME}' (first run downloads it)...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)

    # Start fresh each run, so re-running this script doesn't create
    # duplicate entries in the collection.
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(COLLECTION_NAME)

    print("Embedding and indexing papers in batches (this takes a few minutes)...")
    for start in range(0, len(papers), BATCH_SIZE):
        batch = papers[start:start + BATCH_SIZE]

        texts = [f"{p['title']}. {p['abstract']}" for p in batch]
        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        ids = [p["id"] for p in batch]
        metadatas = [
            {
                "title": p["title"],
                "authors": p["authors"] or "",
                "categories": p["categories"] or "",
                "update_date": p["update_date"] or "",
            }
            for p in batch
        ]

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=[p["abstract"] for p in batch],
            metadatas=metadatas,
        )

        done = min(start + BATCH_SIZE, len(papers))
        print(f"  indexed {done:,} / {len(papers):,} papers")

    print(f"\nDone! Vector index saved to {CHROMA_DIR}")

    print("\nTest search: 'large language model hallucination'")
    query_embedding = model.encode(["large language model hallucination"]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=3)

    for i, (doc_id, meta) in enumerate(zip(results["ids"][0], results["metadatas"][0])):
        print(f"  {i + 1}. [{doc_id}] {meta['title']}")


if __name__ == "__main__":
    main()