
import time
import re
from pathlib import Path

import pandas as pd
import mock_llm


# ==================================================
# 1. CONFIGURATION
# ==================================================

TICKETS_FILE = Path("data/raw/tickets.csv")
EXAMPLES_FILE = Path("data/raw/few_shot_examples.csv")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

RESULTS_FILE = OUTPUT_DIR / "ticket_classification.csv"
METRICS_FILE = OUTPUT_DIR / "prompt_comparison.csv"

URL = mock_llm.URL
MODEL = "mock-llm"

HEADERS = {
    "Authorization": "Bearer local-demo-token",
    "Content-Type": "application/json"
}

VALID_LABELS = [
    "billing",
    "signal",
    "plan_change",
    "cancellation"
]


# ==================================================
# 2. LOAD DATA
# ==================================================

tickets = pd.read_csv(TICKETS_FILE)
examples = pd.read_csv(EXAMPLES_FILE)

required_columns = {
    "ticket_id",
    "subscriber_id",
    "text",
    "true_category"
}

assert required_columns.issubset(tickets.columns)
assert {"text", "label"}.issubset(examples.columns)

tickets["text"] = tickets["text"].fillna("").astype(str)

print("TICKETS LOADED:", len(tickets))
print("FEW-SHOT EXAMPLES:", len(examples))


# ==================================================
# 3. DEFINE THREE PROMPTS
# ==================================================

basic_prompt = """
TICKET CLASSIFIER

Classify the support ticket into one of these categories:
billing, signal, plan_change, cancellation.

Return only the label.
"""

detailed_prompt = """
TICKET CLASSIFIER

You are a customer support ticket classification system.

Choose exactly one category:

billing:
Payment issues, recharge failures, refunds, duplicate charges.

signal:
Signal loss, picture problems, freezing, set-top-box issues.

plan_change:
Plan upgrades, downgrades, plan modifications, add-on changes.

cancellation:
Account closure, subscription cancellation, disconnection.

Identify the customer's main issue.

Return only the label.
"""

few_shot_prompt = detailed_prompt + """

Here are labelled examples:

"""

for _, example in examples.iterrows():

    few_shot_prompt += (
        f"\nTicket: {example['text']}"
        f"\nCategory: {example['label']}\n"
    )

few_shot_prompt += """
Now classify the next ticket.

Return only the label.
"""


PROMPTS = {
    "basic": basic_prompt,
    "detailed": detailed_prompt,
    "few_shot": few_shot_prompt
}


# ==================================================
# 4. MOCK LLM REQUEST WITH RETRY HANDLING
# ==================================================

def classify_with_mock(system_prompt, ticket_text, max_retries=3):

    payload = {
        "model": MODEL,
        "messages": [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": ticket_text
            }
        ],
        "temperature": 0.0,
        "max_tokens": 50
    }

    for attempt in range(max_retries + 1):

        response = mock_llm.post(
            URL,
            headers=HEADERS,
            json=payload,
            timeout=30
        )

        if response.status_code == 200:

            content = (
                response.json()["choices"][0]
                ["message"]["content"]
            ).strip().lower()

            if content in VALID_LABELS:
                return content

            # Fallback for explanatory responses.
            matches = [
                label
                for label in VALID_LABELS
                if re.search(
                    r"\b" + re.escape(label) + r"\b",
                    content
                )
            ]

            if len(matches) == 1:
                return matches[0]

            raise ValueError(
                f"Invalid classifier response: {content}"
            )

        elif response.status_code == 429:

            if attempt == max_retries:
                raise RuntimeError(
                    "Rate limit retries exhausted."
                )

            time.sleep(0.1)
            continue

        else:
            raise RuntimeError(
                f"Mock API error: {response.status_code}"
            )

    raise RuntimeError("Classification failed.")


# ==================================================
# 5. RUN PROMPT COMPARISON
# ==================================================

comparison_rows = []
predictions_by_prompt = {}

actual = (
    tickets["true_category"]
    .astype(str)
    .str.strip()
    .str.lower()
)

for prompt_name, system_prompt in PROMPTS.items():

    print(f"\nRUNNING PROMPT: {prompt_name}")

    mock_llm.reset()

    predictions = []

    for index, ticket in tickets.iterrows():

        prediction = classify_with_mock(
            system_prompt,
            ticket["text"]
        )

        predictions.append(prediction)

        if (index + 1) % 25 == 0:
            print(
                f"Processed {index + 1}/{len(tickets)} tickets"
            )

    correct = sum(
        predicted == true
        for predicted, true in zip(predictions, actual)
    )

    accuracy = correct / len(tickets)

    predictions_by_prompt[prompt_name] = predictions

    comparison_rows.append({
        "prompt": prompt_name,
        "tickets_classified": len(predictions),
        "correct_predictions": correct,
        "incorrect_predictions": len(tickets) - correct,
        "accuracy": round(accuracy, 4),
        "accuracy_percentage": round(accuracy * 100, 2)
    })

    print("Correct predictions:", correct)
    print("Accuracy:", round(accuracy * 100, 2), "%")


# ==================================================
# 6. SELECT BEST PROMPT
# ==================================================

comparison = pd.DataFrame(comparison_rows)

best_index = comparison["accuracy"].idxmax()
best_prompt_name = comparison.loc[best_index, "prompt"]

best_predictions = predictions_by_prompt[best_prompt_name]

print("\nBEST PROMPT:", best_prompt_name)


# ==================================================
# 7. SAVE CLASSIFICATION RESULTS
# ==================================================

results = tickets[
    ["ticket_id", "subscriber_id", "text", "true_category"]
].copy()

results["predicted_category"] = best_predictions

results["correct"] = (
    results["true_category"]
    .astype(str)
    .str.strip()
    .str.lower()
    == results["predicted_category"]
)

results.to_csv(RESULTS_FILE, index=False)
comparison.to_csv(METRICS_FILE, index=False)


# ==================================================
# 8. FINAL REPORT
# ==================================================

print("\nPROMPT COMPARISON")
print(comparison.to_string(index=False))

print("\nBEST PROMPT CLASSIFICATION COUNTS")
print(
    results.groupby(
        ["true_category", "predicted_category"]
    ).size().to_string()
)

print("\nCLASSIFICATION SUMMARY")
print("Total tickets:", len(results))
print("Correct:", int(results["correct"].sum()))
print("Incorrect:", int((~results["correct"]).sum()))
print("Best prompt:", best_prompt_name)

print("\nOUTPUT FILES CREATED")
print(RESULTS_FILE)
print(METRICS_FILE)

print("\nTICKET CLASSIFICATION COMPLETED.")
