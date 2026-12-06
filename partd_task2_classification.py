
"""Part D - Task 2: Ticket classification with three prompt strategies."""

import os
import pandas as pd

import mock_llm
from llm_client import call_llm


TICKET_FILE = "data/raw/tickets.csv"
EXAMPLES_FILE = "data/raw/few_shot_examples.csv"
OUTPUT_FILE = "outputs/ticket_classification.csv"

VALID_LABELS = {
    "billing",
    "signal",
    "plan_change",
    "cancellation",
}


def load_data():
    """Load tickets and few-shot examples."""
    tickets = pd.read_csv(TICKET_FILE)
    examples = pd.read_csv(EXAMPLES_FILE)

    # Remove the four unreadable tickets.
    readable = tickets[
        tickets["text"].notna()
        & (tickets["text"].str.strip() != "")
        & (tickets["text"].str.strip() != "...")
    ].copy()

    return readable, examples


def build_messages(strategy, ticket_text, examples):
    """Build the system and user messages for each strategy."""

    if strategy == "weak":
        system_prompt = """
You are a TICKET CLASSIFIER.
Read the customer support ticket and identify its category.
Explain your decision in a short sentence.
"""

    elif strategy == "zero_shot":
        system_prompt = """
You are a TICKET CLASSIFIER.
Classify the customer support ticket into exactly one of these categories:
billing, signal, plan_change, cancellation.

Return only the label.
Do not provide explanations or additional text.
"""

    elif strategy == "few_shot":
        example_text = "\n".join(
            f"Ticket: {row['text']}\nLabel: {row['label']}"
            for _, row in examples.iterrows()
        )

        system_prompt = f"""
You are a TICKET CLASSIFIER.
Classify the customer support ticket into exactly one of these categories:
billing, signal, plan_change, cancellation.

Here are examples:

{example_text}

Return only the label.
Do not provide explanations or additional text.
"""

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": ticket_text},
    ]


def is_valid_label(prediction):
    """Check whether the model returned exactly one valid category."""
    return prediction.strip().lower() in VALID_LABELS


def run_strategy(strategy, tickets, examples):
    """Classify all readable tickets using one prompt strategy."""

    # Reset mock call counter for an independent run.
    if os.getenv("LLM_MODE", "mock").lower() == "mock":
        mock_llm.reset()

    predictions = []

    for _, ticket in tickets.iterrows():
        messages = build_messages(
            strategy,
            ticket["text"],
            examples,
        )

        prediction = call_llm(
            messages,
            temperature=0.0,
            max_tokens=100,
        )

        prediction = prediction.strip()
        valid = is_valid_label(prediction)

        predictions.append({
            f"{strategy}_prediction": prediction,
            f"{strategy}_valid": valid,
            f"{strategy}_correct": (
                prediction.lower() == ticket["true_category"]
                if valid else False
            ),
        })

    results = pd.DataFrame(predictions)

    valid_count = int(results[f"{strategy}_valid"].sum())
    correct_count = int(results[f"{strategy}_correct"].sum())
    total = len(tickets)

    print(f"\n{'=' * 45}")
    print(f"{strategy.upper()} RESULTS")
    print(f"{'=' * 45}")
    print(f"Total tickets: {total}")
    print(f"Valid predictions: {valid_count}/{total}")
    print(f"Correct predictions: {correct_count}/{total}")
    print(f"Invalid predictions: {total - valid_count}/{total}")
    print(f"Accuracy: {correct_count / total:.4f}")

    return results


def main():
    """Run weak, zero-shot and few-shot classification."""

    tickets, examples = load_data()

    print("Readable tickets:", len(tickets))
    print("Unreadable tickets:", 150 - len(tickets))
    print("Few-shot examples:", len(examples))

    if len(tickets) != 146:
        raise ValueError(
            f"Expected 146 readable tickets, found {len(tickets)}."
        )

    if not set(examples["label"]).issubset(VALID_LABELS):
        raise ValueError("Few-shot examples contain an unknown label.")

    combined = tickets.copy()

    for strategy in ["weak", "zero_shot", "few_shot"]:
        strategy_results = run_strategy(
            strategy,
            tickets,
            examples,
        )

        combined = pd.concat(
            [
                combined.reset_index(drop=True),
                strategy_results.reset_index(drop=True),
            ],
            axis=1,
        )

    os.makedirs("outputs", exist_ok=True)
    combined.to_csv(OUTPUT_FILE, index=False)

    print("\nClassification completed.")
    print(f"Saved results to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
