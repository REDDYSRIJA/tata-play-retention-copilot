
import re
import time
import joblib

from pathlib import Path

import pandas as pd
import chromadb
import mock_llm


# ==================================================
# 1. CONFIGURATION
# ==================================================

EVAL_FILE = Path("data/raw/policy_eval.csv")
DB_DIR = Path("data/chroma_db")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RESULT_FILE = OUTPUT_DIR / "rag_eval.csv"
COMPARISON_FILE = OUTPUT_DIR / "rag_chunk_comparison.csv"

CHUNK_SIZES = [80, 150]
TOP_K = 3

MAX_DISTANCE = 1.8

URL = mock_llm.URL
MODEL = "mock-llm"

HEADERS = {
    "Authorization": "Bearer local-demo-token",
    "Content-Type": "application/json"
}

FALLBACK = "I don't have enough information to answer that."


# ==================================================
# 2. LOAD EVALUATION DATA
# ==================================================

evaluation = pd.read_csv(EVAL_FILE)

required_columns = {
    "question",
    "expected_file",
    "expected_fact"
}

assert required_columns.issubset(evaluation.columns)

print("Evaluation questions:", len(evaluation))
print(
    "Answerable questions:",
    evaluation["expected_file"].notna().sum()
)
print(
    "Unanswerable questions:",
    evaluation["expected_file"].isna().sum()
)


# ==================================================
# 3. CONNECT TO CHROMADB
# ==================================================

client = chromadb.PersistentClient(
    path=str(DB_DIR)
)


# ==================================================
# 4. NORMALIZE TEXT
# ==================================================

def normalize(text):

    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]+", " ", text)

    return " ".join(text.split())


# ==================================================
# 4A. CONTEXT RELEVANCE CHECK
# ==================================================

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "do", "does", "did", "can", "could", "would",
    "what", "when", "where", "which", "who", "how",
    "i", "my", "me", "we", "our", "you", "your",
    "to", "of", "for", "in", "on", "at", "by",
    "and", "or", "if", "it", "this", "that",
    "will", "be", "get", "have", "has", "had",
    "about", "with", "from", "within", "back",
    "right", "away"
}


def has_sufficient_evidence(question, context):

    question_words = set(normalize(question).split())
    context_words = set(normalize(context).split())

    meaningful_question_words = (
        question_words - STOPWORDS
    )

    matching_words = (
        meaningful_question_words & context_words
    )

    return len(matching_words) >= 2


# ==================================================
# 5. RETRIEVE POLICY CONTEXT
# ==================================================

def retrieve(question, chunk_size):

    collection = client.get_collection(
        name=f"policy_chunks_{chunk_size}"
    )

    vectorizer = joblib.load(
        OUTPUT_DIR / f"tfidf_vectorizer_{chunk_size}.joblib"
    )

    query_vector = vectorizer.transform(
        [question]
    ).toarray()

    results = collection.query(
        query_embeddings=query_vector.astype(float).tolist(),
        n_results=min(TOP_K, collection.count())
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
            "distance": float(distance)
        })

    relevant = [
        item for item in retrieved
        if item["distance"] <= MAX_DISTANCE
    ]

    return retrieved, relevant


# ==================================================
# 6. CALL MOCK POLICY ASSISTANT
# ==================================================

def ask_policy_assistant(question, context):

    system_prompt = """
POLICY ASSISTANT

You are a customer support policy assistant.

Answer using only the policy context supplied by the user.

Do not invent facts or use outside knowledge.

If the context does not contain sufficient information,
return exactly:

I don't have enough information to answer that.

Provide a concise answer supported by the context.
"""

    user_prompt = (
        "CONTEXT:\n"
        + context
        + "\n\nQUESTION:\n"
        + question
    )

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        "temperature": 0.0,
        "max_tokens": 250
    }

    for attempt in range(4):

        response = mock_llm.post(
            URL,
            headers=HEADERS,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:

            return (
                response.json()["choices"][0]
                ["message"]["content"]
            ).strip()

        if response.status_code == 429:

            if attempt == 3:
                raise RuntimeError(
                    "Policy assistant retries exhausted."
                )

            time.sleep(0.1)
            continue

        raise RuntimeError(
            f"Mock API error: {response.status_code}"
        )

    raise RuntimeError("Policy assistant failed.")


# ==================================================
# 7. EVALUATE BOTH CHUNK SIZES
# ==================================================

all_results = []

for chunk_size in CHUNK_SIZES:

    print(f"\nEVALUATING CHUNK SIZE: {chunk_size}")

    mock_llm.reset()

    for index, row in evaluation.iterrows():

        question = str(row["question"])

        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        is_answerable = pd.notna(expected_file)

        retrieved, relevant = retrieve(
            question,
            chunk_size
        )

        context = "\n\n".join(
            item["text"] for item in relevant
        )

        # Check whether the context contains
        # sufficient meaningful question terms.

        sufficient_evidence = (
            bool(context)
            and has_sufficient_evidence(
                question,
                context
            )
        )

        if not sufficient_evidence:

            answer = FALLBACK

        else:

            answer = ask_policy_assistant(
                question,
                context
            )

        # ------------------------------------------
        # EVALUATE ANSWERABLE QUESTIONS
        # ------------------------------------------

        if is_answerable:

            expected_file = str(expected_file)
            expected_fact = str(expected_fact)

            correct_source = any(
                item["source"] == expected_file
                for item in relevant
            )

            retrieved_text = " ".join(
                item["text"] for item in relevant
            )

            correct_fact_retrieved = (
                normalize(expected_fact)
                in normalize(retrieved_text)
            )

            retrieval_hit = (
                correct_source
                and correct_fact_retrieved
            )

            answer_correct = (
                normalize(expected_fact)
                in normalize(answer)
            )

            # Not applicable for answerable questions.
            abstention_correct = None

        # ------------------------------------------
        # EVALUATE UNANSWERABLE QUESTIONS
        # ------------------------------------------

        else:

            retrieval_hit = None

            answer_correct = (
                answer == FALLBACK
            )

            abstention_correct = (
                answer == FALLBACK
            )

        all_results.append({

            "chunk_size": chunk_size,

            "question": question,

            "expected_file": expected_file,

            "expected_fact": expected_fact,

            "answerable": is_answerable,

            "retrieved_sources": "; ".join(
                dict.fromkeys(
                    item["source"] for item in relevant
                )
            ),

            "top_distance": (
                retrieved[0]["distance"]
                if retrieved else None
            ),

            "relevant_chunks": len(relevant),

            "sufficient_evidence": sufficient_evidence,

            "retrieval_hit": retrieval_hit,

            "answer": answer,

            "answer_correct": answer_correct,

            "abstention_correct": abstention_correct
        })

        print(
            f"Question {index + 1}/{len(evaluation)} "
            f"| Answerable: {is_answerable} "
            f"| Evidence: {sufficient_evidence} "
            f"| Correct: {answer_correct}"
        )


# ==================================================
# 8. SAVE DETAILED EVALUATION
# ==================================================

results = pd.DataFrame(all_results)

results.to_csv(
    RESULT_FILE,
    index=False
)


# ==================================================
# 9. CHUNK SIZE COMPARISON
# ==================================================

comparison_rows = []

for chunk_size in CHUNK_SIZES:

    subset = results[
        results["chunk_size"] == chunk_size
    ]

    answerable = subset[
        subset["answerable"]
    ]

    unanswerable = subset[
        ~subset["answerable"]
    ]

    retrieval_accuracy = (
        answerable["retrieval_hit"].mean()
    )

    answer_accuracy = (
        answerable["answer_correct"].mean()
    )

    abstention_accuracy = (
        unanswerable["abstention_correct"].mean()
    )

    comparison_rows.append({

        "chunk_size": chunk_size,

        "total_questions": len(subset),

        "answerable_questions": len(answerable),

        "unanswerable_questions": len(unanswerable),

        "retrieval_accuracy": retrieval_accuracy,

        "answer_accuracy": answer_accuracy,

        "abstention_accuracy": abstention_accuracy,

        "overall_correct_answers": (
            subset["answer_correct"].sum()
        ),

        "overall_accuracy": (
            subset["answer_correct"].mean()
        )
    })


comparison = pd.DataFrame(comparison_rows)

comparison.to_csv(
    COMPARISON_FILE,
    index=False
)


# ==================================================
# 10. FINAL REPORT
# ==================================================

print("\nRAG CHUNK SIZE COMPARISON")

print(
    comparison.to_string(index=False)
)

print("\nDETAILED QUESTION RESULTS")

print(
    results[
        [
            "chunk_size",
            "question",
            "sufficient_evidence",
            "retrieval_hit",
            "answer_correct",
            "abstention_correct"
        ]
    ].to_string(index=False)
)

print("\nOUTPUT FILES")
print(RESULT_FILE)
print(COMPARISON_FILE)

print("\nRAG EVALUATION COMPLETED.")
