
import json
import time

from pathlib import Path
from typing import Literal

import pandas as pd
import mock_llm

from pydantic import BaseModel, Field, ValidationError

# ==================================================
# 1. CONFIGURATION
# ==================================================

PRIORITY_FILE = Path("outputs/retention_priority.csv")
POLICY_FILE = Path("data/policies/retention_offers_policy.txt")
OUTPUT_FILE = Path("outputs/retention_briefs.jsonl")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

URL = mock_llm.URL
MODEL = "mock-llm"

HEADERS = {
    "Authorization": "Bearer local-demo-token",
    "Content-Type": "application/json"
}

# ==================================================
# 2. PYDANTIC OUTPUT SCHEMA
# ==================================================

class RetentionBrief(BaseModel):

    subscriber_id: str = Field(
        pattern=r"^TP\d{5}$"
    )

    risk_band: Literal["High", "Low"]

    recommended_action: str = Field(
        min_length=5
    )

    policy_source: str = Field(
        min_length=5
    )

# ==================================================
# 3. LOAD DATA
# ==================================================

priority = pd.read_csv(PRIORITY_FILE)

policy_context = POLICY_FILE.read_text(
    encoding="utf-8"
)

high_risk = priority[
    priority["risk_band"] == "High"
].copy()

print("TOTAL PRIORITY RECORDS:", len(priority))
print("HIGH-RISK SUBSCRIBERS:", len(high_risk))

# ==================================================
# 4. DEFINE ALLOWED POLICY ACTIONS
# ==================================================

ACTION_FAILED_RECHARGES = (
    "Auto-renew setup call and 7-day grace extension"
)

ACTION_LOYALTY = (
    "15% loyalty discount on the next three recharges"
)

ACTION_ADDON = (
    "Free add-on pack for 2 months"
)

def expected_action(row):

    # Convert pandas float values such as 3.0 to integers.
    failed_recharges = int(
        float(row["failed_recharges_6m"])
    )

    tenure = int(
        float(row["tenure_months"])
    )

    if failed_recharges >= 3:
        return ACTION_FAILED_RECHARGES

    if tenure >= 12:
        return ACTION_LOYALTY

    return ACTION_ADDON

# ==================================================
# 5. CALL MOCK LLM
# ==================================================

def generate_brief(row):

    # IMPORTANT:
    # The mock LLM parses these fields as integers.
    # Do not send values such as 3.0 or 24.0.

    tenure = int(float(row["tenure_months"]))
    failed_recharges = int(
        float(row["failed_recharges_6m"])
    )

    user_facts = f"""
subscriber_id: {row['subscriber_id']}
risk_band: {row['risk_band']}
tenure_months: {tenure}
failed_recharges_6m: {failed_recharges}
churn_probability: {float(row['churn_probability']):.6f}
predicted_next_cycle_recharge_inr: {float(row['predicted_next_cycle_recharge_inr']):.2f}
closure_request_logged: {row['closure_request_logged']}
"""

    user_prompt = (
        user_facts
        + "\nPOLICY CONTEXT:\n"
        + policy_context
    )

    system_prompt = """
RETENTION BRIEF

Generate a concise retention brief using the subscriber
facts and policy context supplied by the user.

Return only valid JSON with these four fields:

{
    "subscriber_id": "TP00000",
    "risk_band": "High",
    "recommended_action": "policy-based action",
    "policy_source": "retention_offers_policy.txt"
}

Follow these rules exactly:

1. If risk_band is High and failed_recharges_6m is
   at least 3, recommend an auto-renew setup call and
   7-day grace extension instead of a discount.

2. Otherwise, if risk_band is High and tenure is
   at least 12 months, recommend a 15 percent loyalty
   discount on the next three recharges.

3. Otherwise, if risk_band is High, recommend a free
   add-on pack for 2 months.

4. Do not invent policy conditions or offers.

Use only the supplied policy context.
"""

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

            content = (
                response.json()["choices"][0]
                ["message"]["content"]
            ).strip()

            return content

        if response.status_code == 429:

            if attempt == 3:
                raise RuntimeError(
                    "Retention brief retries exhausted."
                )

            time.sleep(0.1)
            continue

        raise RuntimeError(
            f"Mock API error: {response.status_code}"
        )

    raise RuntimeError("Brief generation failed.")

# ==================================================
# 6. VALIDATE POLICY COMPLIANCE
# ==================================================


def validate_policy_action(row, brief):

    expected = expected_action(row)
    received = brief.recommended_action.lower().strip()

    # Normalize punctuation and common wording differences.
    normalized = (
        received
        .replace(".", "")
        .replace(",", "")
        .replace("-", " ")
        .replace("%", " percent")
    )

    if expected == ACTION_FAILED_RECHARGES:

        valid_phrases = [
            "auto renew setup call",
            "7 day grace extension"
        ]

        if not all(
            phrase in normalized
            for phrase in valid_phrases
        ):
            raise ValueError(
                f"Incorrect failed-recharge action: "
                f"{brief.recommended_action}"
            )

        if "instead of a discount" not in normalized and "discount" in normalized:
            raise ValueError(
                "Failed-recharge action must not recommend a discount."
            )

    elif expected == ACTION_LOYALTY:

        valid = (
            "loyalty discount" in normalized
            and "15 percent" in normalized
            and (
                "next three recharges" in normalized
                or "next 3 recharges" in normalized
            )
        )

        if not valid:
            raise ValueError(
                f"Incorrect loyalty action: "
                f"{brief.recommended_action}"
            )

    elif expected == ACTION_ADDON:

        valid = (
            "free add on pack" in normalized
            and "2 months" in normalized
        )

        if not valid:
            raise ValueError(
                f"Incorrect add-on action: "
                f"{brief.recommended_action}"
            )

    if brief.subscriber_id != row["subscriber_id"]:
        raise ValueError(
            "Generated subscriber ID does not match input."
        )

    if brief.risk_band != "High":
        raise ValueError(
            "Retention brief has incorrect risk band."
        )

    # The mock LLM returns "unknown" for policy_source.
    # The application assigns source attribution from the policy
    # file actually supplied in the prompt.

# ==================================================
# 7. GENERATE AND VALIDATE BRIEFS
# ==================================================

mock_llm.reset()

successful_briefs = []
failed_briefs = []

for index, row in high_risk.iterrows():

    subscriber_id = row["subscriber_id"]

    try:

        raw_response = generate_brief(row)

        parsed_json = json.loads(raw_response)

        brief = RetentionBrief.model_validate(
            parsed_json
        )

        validate_policy_action(
            row,
            brief
        )

        # Add application-level source attribution.
        # The mock LLM returns "unknown", so the application records
        # the actual policy file supplied in the prompt.
        final_brief = brief.model_dump()
        final_brief["policy_source"] = POLICY_FILE.name
        final_brief["source_attribution"] = (
            "Assigned by the application from the policy document "
            "provided to the mock LLM; not generated by the model."
        )

        # Add operational safeguards outside mock output.
        final_brief["offer_eligibility"] = (
            row["offer_eligibility"]
        )

        final_brief["previous_offer_within_180_days"] = (
            row["previous_offer_within_180_days"]
        )

        final_brief["approval_status"] = (
            "Pending retention desk approval"
        )

        final_brief["coupon_conflict_check"] = (
            "Pending verification"
        )

        final_brief["policy_validated"] = True

        final_brief["churn_probability"] = float(
            row["churn_probability"]
        )

        successful_briefs.append(final_brief)

    except (
        json.JSONDecodeError,
        ValidationError,
        ValueError,
        RuntimeError
    ) as error:

        failed_briefs.append({
            "subscriber_id": subscriber_id,
            "error": str(error)
        })

    print(
        f"Processed {len(successful_briefs) + len(failed_briefs)}"
        f"/{len(high_risk)} | {subscriber_id}"
    )

# ==================================================
# 8. SAVE JSONL OUTPUT
# ==================================================

with open(
    OUTPUT_FILE,
    "w",
    encoding="utf-8"
) as file:

    for brief in successful_briefs:

        file.write(
            json.dumps(brief) + "\n"
        )

# ==================================================
# 9. FINAL REPORT
# ==================================================

print("\nRETENTION BRIEF SUMMARY")

print("High-risk subscribers:", len(high_risk))
print("Successful briefs:", len(successful_briefs))
print("Failed briefs:", len(failed_briefs))

if successful_briefs:

    action_counts = pd.Series([
        item["recommended_action"]
        for item in successful_briefs
    ]).value_counts()

    print("\nRECOMMENDED ACTION DISTRIBUTION")
    print(action_counts.to_string())

print("\nFAILED RECORDS")

for item in failed_briefs[:10]:
    print(item)

print("\nOUTPUT FILE:", OUTPUT_FILE)

assert len(successful_briefs) + len(failed_briefs) == len(high_risk)

print("\nRETENTION BRIEF GENERATION COMPLETED.")