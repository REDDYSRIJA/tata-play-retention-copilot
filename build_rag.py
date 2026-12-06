
import re
import shutil

from pathlib import Path

import chromadb
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ==================================================
# CONFIGURATION
# ==================================================

POLICY_DIR = Path("data/policies")
DB_DIR = Path("data/chroma_db")

CHUNK_SIZES = [80, 150]
OVERLAP = 20

TOP_K = 3


# ==================================================
# LOAD POLICY DOCUMENTS
# ==================================================

documents = []

for path in sorted(POLICY_DIR.glob("*.txt")):

    text = path.read_text(encoding="utf-8")

    documents.append({
        "source": path.name,
        "text": text
    })

if len(documents) != 5:
    raise ValueError(
        f"Expected 5 policy files, found {len(documents)}"
    )

print("Policy documents loaded:", len(documents))


# ==================================================
# TEXT CHUNKING
# ==================================================

def create_chunks(text, chunk_size, overlap):

    words = text.split()
    chunks = []

    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            continue

        chunks.append(" ".join(chunk_words))

    return chunks


# ==================================================
# PREPARE CHUNKS
# ==================================================

all_chunk_sets = {}

for chunk_size in CHUNK_SIZES:

    chunk_records = []

    for document in documents:

        chunks = create_chunks(
            document["text"],
            chunk_size,
            OVERLAP
        )

        for index, chunk in enumerate(chunks):

            chunk_records.append({
                "id": (
                    f"{document['source']}_"
                    f"{chunk_size}_{index}"
                ),
                "source": document["source"],
                "chunk_index": index,
                "text": chunk
            })

    all_chunk_sets[chunk_size] = chunk_records

    print(
        f"Chunk size {chunk_size}: "
        f"{len(chunk_records)} chunks"
    )


# ==================================================
# BUILD TF-IDF EMBEDDINGS
# ==================================================

client = chromadb.PersistentClient(
    path=str(DB_DIR)
)

for chunk_size, records in all_chunk_sets.items():

    collection_name = f"policy_chunks_{chunk_size}"

    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"description": "Tata Play synthetic policy chunks"}
    )

    texts = [record["text"] for record in records]

    vectorizer = TfidfVectorizer(
        stop_words="english",
        ngram_range=(1, 2)
    )

    vectors = vectorizer.fit_transform(texts).toarray()

    collection.add(
        ids=[record["id"] for record in records],
        documents=texts,
        metadatas=[
            {
                "source": record["source"],
                "chunk_index": record["chunk_index"]
            }
            for record in records
        ],
        embeddings=vectors.astype(float).tolist()
    )

    # Save vectorizer for query transformation.
    import joblib

    joblib.dump(
        vectorizer,
        f"outputs/tfidf_vectorizer_{chunk_size}.joblib"
    )

    print(
        f"Stored {len(records)} chunks "
        f"in {collection_name}"
    )


# ==================================================
# RETRIEVAL FUNCTION
# ==================================================

def retrieve(question, chunk_size, top_k=TOP_K):

    collection = client.get_collection(
        f"policy_chunks_{chunk_size}"
    )

    import joblib

    vectorizer = joblib.load(
        f"outputs/tfidf_vectorizer_{chunk_size}.joblib"
    )

    query_vector = vectorizer.transform(
        [question]
    ).toarray()

    results = collection.query(
        query_embeddings=query_vector.astype(float).tolist(),
        n_results=min(top_k, collection.count())
    )

    retrieved = []

    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):

        retrieved.append({
            "text": text,
            "source": metadata["source"],
            "distance": distance
        })

    return retrieved


# ==================================================
# RETRIEVAL SANITY TEST
# ==================================================

test_question = (
    "My top-up money was deducted but the recharge "
    "did not go through. When will I get it back?"
)

for chunk_size in CHUNK_SIZES:

    print(f"\nRETRIEVAL TEST: CHUNK SIZE {chunk_size}")

    retrieved = retrieve(test_question, chunk_size)

    for result in retrieved:

        print("\nSource:", result["source"])
        print("Distance:", round(result["distance"], 4))
        print("Text:", result["text"])


print("\nRAG INDEXING COMPLETED.")
