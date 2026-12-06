
"""Part D - Task 3: Pydantic ticket extraction with retry and review."""

import os
import json
import re

import pandas as pd
import mock_llm

from typing import Optional, Literal
from pydantic import BaseModel, Field, StrictBool, StrictInt, field_validator

from llm_client import call_llm


TICKET_FILE = "data/raw/tickets.csv"
OUTPUT_FILE = "outputs/ticket_extractions.jsonl"

VALID_CATEGORIES = (
    "billing",
    "signal",
    "plan_change",
    "cancellation",
)


class TicketExtraction(BaseModel):
    """Validated structured ticket information."""

    subscriber_id: Optional[str] = None
    category: Literal[
        "billing",
        "signal",
        "plan_change",
        "cancellation",
    ]
    urgency: StrictInt = Field(ge=1, le=5)
    wants_refund: StrictBool

    @field_validator("subscriber_id")
    @classmethod
    def validate_subscriber_id(cls, value):
        if value is not None and not re.fullmatch(r"TP\d{5}", value):
            raise ValueError("Invalid subscriber ID format")
        return value


def extract_ticket(ticket_text):
    """Call the LLM and validate its JSON response."""

    messages = [
        {
            "role": "system",
            "content": """
You are a TICKET EXTRACTOR.

Extract these fields from the customer ticket:
- subscriber_id: subscriber ID such as TP01234, or null
- category: billing, signal, plan_change, or cancellation
- urgency: integer from 1 to 5
- wants_refund: true or false

Return ONLY valid JSON.
Do not include explanations, Markdown, or additional text.
""",
        },
        {
            "role": "user",
            "content": ticket_text,
        },
    ]

    first_error = None

    # First attempt.
    response = call_llm(
        messages,
        temperature=0.0,
        max_tokens=200,
    )

    try:
        data = json.loads(response)
        validated = TicketExtraction.model_validate(data)

        return validated, "first_attempt", None

    except (json.JSONDecodeError, ValueError) as error:
        first_error = str(error)

    

    # One retry with validation feedback.
    retry_messages = messages + [
        {
            "role": "user",
            "content": (
                "VALIDATION ERROR: "
                + first_error
                + "\nPlease correct the response and return valid JSON only."
            ),
        }
    ]

    try:
        response = call_llm(
            retry_messages,
            temperature=0.0,
            max_tokens=200,
        )

        data = json.loads(response)
        validated = TicketExtraction.model_validate(data)

        return validated, "retry_success", first_error

    except (json.JSONDecodeError, ValueError) as error:
        return None, "manual_review", str(error)


def main():
    tickets = pd.read_csv(TICKET_FILE)

    if os.getenv("LLM_MODE", "mock").lower() == "mock":
        mock_llm.reset()

    os.makedirs("outputs", exist_ok=True)

    results = []
    first_attempt_count = 0
    retry_success_count = 0
    manual_review_count = 0

    with open(OUTPUT_FILE, "w", encoding="utf-8") as output:
        for _, ticket in tickets.iterrows():

            extracted, status, error = extract_ticket(ticket["text"])

            if status == "first_attempt":
                first_attempt_count += 1
            elif status == "retry_success":
                retry_success_count += 1
            else:
                manual_review_count += 1

            record = {
                "ticket_id": ticket["ticket_id"],
                "source_subscriber_id": ticket["subscriber_id"],
                "extraction": (
                    extracted.model_dump()
                    if extracted is not None
                    else None
                ),
                "status": status,
                "error": error,
            }

            results.append(record)

            output.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    total = len(tickets)

    print("\n" + "=" * 45)
    print("TASK 3 EXTRACTION RESULTS")
    print("=" * 45)

    print("Total tickets:", total)
    print("First attempt successes:", first_attempt_count)
    print("Retry successes:", retry_success_count)
    print("Manual review:", manual_review_count)

    valid_count = first_attempt_count + retry_success_count

    print("Total valid extractions:", valid_count)
    print("Success rate:", round(valid_count / total * 100, 2), "%")

    if os.getenv("LLM_MODE", "mock").lower() == "mock":
        total_api_calls = mock_llm._state["calls"]
        print("Total mock API calls:", total_api_calls)
        print("Rate-limit count is not independently measured .")

    print("\nStatus breakdown:")
    print(pd.Series([r["status"] for r in results]).value_counts())

    print("\nSaved output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
