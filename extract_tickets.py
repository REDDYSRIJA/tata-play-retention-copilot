
import json
import re
import time

from pathlib import Path

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ConfigDict, ValidationError


# ==================================================
# 1. CONFIGURATION
# ==================================================

TICKETS_FILE = Path("data/raw/tickets.csv")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "ticket_extractions.jsonl"
SUMMARY_FILE = OUTPUT_DIR / "extraction_summary.csv"

URL = mock_llm.URL
MODEL = "mock-llm"

HEADERS = {
    "Authorization": "Bearer local-demo-token",
    "Content-Type": "application/json"
}

VALID_CATEGORIES = {
    "billing",
    "signal",
    "plan_change",
    "cancellation"
}


# ==================================================
# 2. PYDANTIC MODEL
# ==================================================

class TicketExtraction(BaseModel):

    model_config = ConfigDict(extra="forbid")

    subscriber_id: str | None

    category: str = Field(
        description="Support ticket category"
    )

    urgency: int = Field(
        ge=1,
        le=5,
        description="Urgency score from 1 to 5"
    )

    wants_refund: bool

    @classmethod
    def validate_category(cls, value):
        if value not in VALID_CATEGORIES:
            raise ValueError("Invalid category")
        return value


# ==================================================
# 3. LOAD TICKETS
# ==================================================

tickets = pd.read_csv(TICKETS_FILE)

print("Tickets loaded:", len(tickets))


# ==================================================
# 4. EXTRACTOR PROMPT
# ==================================================

SYSTEM_PROMPT = """
TICKET EXTRACTOR

Extract structured information from the customer support ticket.

Return valid JSON with exactly these fields:

{
    "subscriber_id": "TP00000 or null",
    "category": "billing, signal, plan_change, or cancellation",
    "urgency": 1,
    "wants_refund": false
}

Rules:
- urgency must be an integer between 1 and 5.
- category must be one of the four permitted categories.
- wants_refund must be a boolean.
- subscriber_id must be a subscriber identifier or null.
- Do not include explanations or Markdown.
"""


# ==================================================
# 5. MOCK LLM REQUEST
# ==================================================

def call_extractor(ticket_text, validation_error=None):

    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": ticket_text
        }
    ]

    if validation_error:
        messages.append({
            "role": "user",
            "content": (
                "VALIDATION ERROR: "
                + validation_error
                + ". Return corrected valid JSON."
            )
        })

    for attempt in range(4):

        response = mock_llm.post(
            URL,
            headers=HEADERS,
            json={
                "model": MODEL,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": 200
            },
            timeout=30
        )

        if response.status_code == 200:
            return response.json()["choices"][0]["message"]["content"]

        if response.status_code == 429:
            if attempt == 3:
                raise RuntimeError("Rate limit retries exhausted.")

            time.sleep(0.1)
            continue

        raise RuntimeError(
            f"Mock API error: {response.status_code}"
        )

    raise RuntimeError("Extractor request failed.")


# ==================================================
# 6. JSON PARSING AND PYDANTIC VALIDATION
# ==================================================

def validate_extraction(raw_response):

    # Reject explanatory text and malformed JSON.
    data = json.loads(raw_response)

    # Enforce category membership.
    if data.get("category") not in VALID_CATEGORIES:
        raise ValueError(
            "category must be one of "
            + ", ".join(sorted(VALID_CATEGORIES))
        )

    # Validate subscriber ID format.
    subscriber_id = data.get("subscriber_id")

    if subscriber_id is not None:
        if not re.fullmatch(r"TP\d{5}", subscriber_id):
            raise ValueError("Invalid subscriber_id format")

    return TicketExtraction.model_validate(data)


# ==================================================
# 7. PROCESS ALL TICKETS WITH VALIDATION RETRY
# ==================================================

mock_llm.reset()

records = []

success_count = 0
retry_count = 0
unreadable_count = 0
failure_count = 0

for index, ticket in tickets.iterrows():

    ticket_id = ticket["ticket_id"]
    ticket_text = str(ticket["text"])

    print(
        f"\nProcessing {index + 1}/{len(tickets)}: {ticket_id}"
    )

    # Handle unreadable tickets separately.
    if ticket_text.strip() in ("", "..."):

        records.append({
            "ticket_id": ticket_id,
            "subscriber_id": ticket["subscriber_id"],
            "category": None,
            "urgency": None,
            "wants_refund": None,
            "status": "unreadable",
            "attempts": 0
        })

        unreadable_count += 1
        continue

    validation_error = None
    extracted = None
    status = "failed"
    attempts = 0

    for attempt in range(2):

        attempts += 1

        try:
            raw_response = call_extractor(
                ticket_text,
                validation_error
            )

            extracted = validate_extraction(raw_response)

            status = "success"

            if attempt == 1:
                retry_count += 1

            success_count += 1
            break

        except (
            json.JSONDecodeError,
            ValidationError,
            ValueError
        ) as error:

            validation_error = str(error)

            print("Validation failed:", validation_error)

            if attempt == 0:
                print("Retrying with validation feedback...")

    if extracted is None:
        failure_count += 1

    records.append({
        "ticket_id": ticket_id,
        "subscriber_id": (
            extracted.subscriber_id
            if extracted else ticket["subscriber_id"]
        ),
        "category": extracted.category if extracted else None,
        "urgency": extracted.urgency if extracted else None,
        "wants_refund": (
            extracted.wants_refund if extracted else None
        ),
        "status": status,
        "attempts": attempts
    })


# ==================================================
# 8. SAVE JSONL OUTPUT
# ==================================================

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

    for record in records:
        file.write(json.dumps(record) + "\n")


# ==================================================
# 9. SAVE SUMMARY
# ==================================================

summary = pd.DataFrame([
    {
        "metric": "total_tickets",
        "value": len(tickets)
    },
    {
        "metric": "successful_extractions",
        "value": success_count
    },
    {
        "metric": "validation_retries",
        "value": retry_count
    },
    {
        "metric": "unreadable_tickets",
        "value": unreadable_count
    },
    {
        "metric": "failed_extractions",
        "value": failure_count
    }
])

summary.to_csv(SUMMARY_FILE, index=False)


# ==================================================
# 10. FINAL REPORT
# ==================================================

print("\nSTRUCTURED EXTRACTION SUMMARY")

print("Total tickets:", len(tickets))
print("Successful extractions:", success_count)
print("Validation retries:", retry_count)
print("Unreadable tickets:", unreadable_count)
print("Failed extractions:", failure_count)

print("\nOUTPUT FILES")
print(OUTPUT_FILE)
print(SUMMARY_FILE)

print("\nSTRUCTURED EXTRACTION COMPLETED.")
