
"""Part D - Task 5: Retention Copilot Briefs."""
from features import add_recharge_features
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Literal

import chromadb
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
from sentence_transformers import SentenceTransformer

import mock_llm
from llm_client import call_llm


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATABASE = "data/tataplay.db"
MODEL_FILE = "outputs/churn_model.joblib"
PRIORITY_FILE = "outputs/retention_priority.csv"
POLICY_FILE = "data/policies/retention_offers_policy.txt"
OUTPUT_FILE = "outputs/retention_briefs.jsonl"

CUTOFF = pd.Timestamp("2026-03-31")
START_DATE = pd.Timestamp("2025-10-01")

EMBEDDING_MODEL = "all-MiniLM-L6-v2"

CHUNK_SIZE = 400
CHUNK_OVERLAP = 60

HIGH_THRESHOLD = 0.40
MEDIUM_THRESHOLD = 0.20


# Exact feature names used by the trained model.
MODEL_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew",
]


# --------------------------------------------------
# PYDANTIC OUTPUT MODEL
# --------------------------------------------------

class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

def build_features():
    """Rebuild Part B features using the SQLite database."""

    connection = sqlite3.connect(DATABASE)

    try:
        subscribers = pd.read_sql_query(
            "SELECT * FROM subscribers",
            connection,
        )

        recharges = pd.read_sql_query(
            "SELECT * FROM recharges",
            connection,
        )
    finally:
        connection.close()

    recharges["recharge_date"] = pd.to_datetime(
        recharges["recharge_date"],
        errors="coerce",
    )

    # Same six-month observation window as Part B.
    recharges = recharges[
        recharges["recharge_date"].between(
            START_DATE,
            CUTOFF,
        )
    ].copy()

    recharges["success_flag"] = (
        recharges["status"] == "success"
    ).astype(int)

    recharges["failed_flag"] = (
        recharges["status"] == "failed"
    ).astype(int)

    recharge_features = recharges.groupby(
        "subscriber_id"
    ).agg(
        n_success_6m=("success_flag", "sum"),
        n_failed_6m=("failed_flag", "sum"),
    )

    last_success = (
        recharges[
            recharges["status"] == "success"
        ]
        .groupby("subscriber_id")["recharge_date"]
        .max()
        .rename("last_success_date")
    )

    recharge_features = recharge_features.join(
        last_success
    )

    data = subscribers.merge(
        recharge_features,
        on="subscriber_id",
        how="left",
    )

    data["n_success_6m"] = (
        data["n_success_6m"].fillna(0).astype(int)
    )

    data["n_failed_6m"] = (
        data["n_failed_6m"].fillna(0).astype(int)
    )

    data["recency_days"] = (
        CUTOFF - data["last_success_date"]
    ).dt.days

    data.drop(
        columns=["last_success_date"],
        inplace=True,
    )

    return data


# --------------------------------------------------
# MODEL SCORING AND PART C VALIDATION
# --------------------------------------------------

def score_priority_subscribers(features):
    """Score the Part C shortlist and compare probabilities."""

    model = joblib.load(MODEL_FILE)
    priority = pd.read_csv(PRIORITY_FILE)

    if len(priority) != 15:
        raise ValueError(
            f"Expected 15 priority subscribers, found {len(priority)}."
        )

    if "feature_names_in_" in dir(model):
        model_features = list(model.feature_names_in_)
    else:
        model_features = MODEL_FEATURES

    if model_features != MODEL_FEATURES:
        raise ValueError(
            "Model feature names do not match the expected Part B features."
        )

    selected = priority[
        ["subscriber_id", "churn_probability"]
    ].merge(
        features,
        on="subscriber_id",
        how="left",
        validate="one_to_one",
    )

    if selected[MODEL_FEATURES].isnull().all(axis=1).any():
        raise ValueError(
            "Some priority subscribers are missing feature records."
        )

    predicted = model.predict_proba(
        selected[MODEL_FEATURES]
    )[:, 1]

    selected["recalculated_probability"] = predicted

    selected["probability_matches"] = (
        selected["churn_probability"].round(4)
        == selected["recalculated_probability"].round(4)
    )

    print("\nMODEL VALIDATION")
    print("Priority subscribers:", len(selected))
    print(
        "Matching probabilities:",
        f"{selected['probability_matches'].sum()}/{len(selected)}",
    )

    if not selected["probability_matches"].all():
        mismatches = selected.loc[
            ~selected["probability_matches"],
            [
                "subscriber_id",
                "churn_probability",
                "recalculated_probability",
            ],
        ]

        print("\nProbability mismatches:")
        print(mismatches.to_string(index=False))

        raise AssertionError(
            "Recalculated probabilities do not match Part C to 4 decimals."
        )

    return selected


# --------------------------------------------------
# RISK BANDS
# --------------------------------------------------

def assign_risk_band(probability):
    if probability >= HIGH_THRESHOLD:
        return "High"

    if probability >= MEDIUM_THRESHOLD:
        return "Medium"

    return "Low"


# --------------------------------------------------
# POLICY RETRIEVAL
# --------------------------------------------------

def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == len(text):
            break

        start += chunk_size - overlap

    return chunks


def build_policy_collection(model):
    """Build a ChromaDB collection from the retention policy."""

    with open(POLICY_FILE, "r", encoding="utf-8") as file:
        policy_text = file.read().strip()

    chunks = split_text(policy_text)

    embeddings = model.encode(
        chunks,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    client = chromadb.Client()

    collection = client.create_collection(
        name="retention_policy_task5",
        metadata={"hnsw:space": "cosine"},
    )

    collection.add(
        ids=[f"retention_{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[
            {
                "filename": "retention_offers_policy.txt",
                "chunk_index": i,
            }
            for i in range(len(chunks))
        ],
        embeddings=embeddings.tolist(),
    )

    return client, collection


def retrieve_policy(subscriber, model, collection):
    """Retrieve policy chunks relevant to the subscriber."""

    query = (
        "Retention offers for a subscriber with "
        f"risk band {subscriber['risk_band']}, "
        f"tenure {subscriber['tenure_months']} months, "
        f"and {subscriber['n_failed_6m']} failed recharges "
        "in the last six months. "
        "Check auto-renew setup call, 7 day grace extension, "
        "15 percent loyalty discount, free add-on pack, "
        "and monitoring eligibility."
    )

    embedding = model.encode(
        [query],
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    result = collection.query(
        query_embeddings=embedding.tolist(),
        n_results=3,
        include=["documents", "metadatas", "distances"],
    )

    retrieved = []

    for document, metadata, distance in zip(
        result["documents"][0],
        result["metadatas"][0],
        result["distances"][0],
    ):
        retrieved.append({
            "text": document,
            "filename": metadata["filename"],
            "similarity": 1.0 - float(distance),
        })

    return retrieved


# --------------------------------------------------
# LLM BRIEF GENERATION
# --------------------------------------------------

def generate_brief(subscriber, retrieved):
    """Generate a structured retention brief."""

    context = "\n\n".join(
        f"[{item['filename']}] {item['text']}"
        for item in retrieved
    )

    user_content = (
        f"subscriber_id: {subscriber['subscriber_id']}\n"
        f"risk_band: {subscriber['risk_band']}\n"
        f"tenure_months: {int(subscriber['tenure_months'])}\n"
        f"failed_recharges_6m: {int(subscriber['n_failed_6m'])}\n"
        f"POLICY CONTEXT:\n{context}"
    )

    messages = [
        {
            "role": "system",
            "content": """
You are a RETENTION BRIEF assistant.

Create a concise retention recommendation.
Use only the supplied policy context.
Do not invent offers or policy rules.
Return valid JSON with these four fields:
subscriber_id, risk_band, recommended_action, policy_source.
""",
        },
        {
            "role": "user",
            "content": user_content,
        },
    ]

    response = call_llm(
        messages,
        temperature=0.0,
        max_tokens=250,
    )

    # Parse and validate the returned JSON.
    try:
        brief = RetentionBrief.model_validate_json(response)
    except AttributeError:
        brief = RetentionBrief.parse_raw(response)

    return brief


# --------------------------------------------------
# CONSISTENCY VALIDATION
# --------------------------------------------------

def validate_consistency(brief, subscriber):
    """Check that the brief follows the retention policy."""

    if brief.subscriber_id != subscriber["subscriber_id"]:
        raise ValueError("Subscriber ID mismatch.")

    if brief.risk_band != subscriber["risk_band"]:
        raise ValueError("Risk band mismatch.")

    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError("Incorrect policy source.")

    band = subscriber["risk_band"]
    tenure = int(subscriber["tenure_months"])
    failed = int(subscriber["n_failed_6m"])

    if band == "High" and failed >= 3:
        expected = (
            "Offer an auto-renew setup call and a "
            "7 day grace extension."
        )

    elif band == "High" and tenure >= 12:
        expected = (
            "Offer a loyalty discount of 15 percent "
            "on the next three recharges."
        )

    elif band == "High":
        expected = "Offer a free add-on pack for 2 months."

    else:
        expected = (
            "No retention offer applies; "
            "keep monitoring the account."
        )

    if brief.recommended_action != expected:
        raise ValueError(
            "Recommended action does not match policy. "
            f"Expected: {expected!r}; "
            f"received: {brief.recommended_action!r}"
        )

    return True


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    Path("outputs").mkdir(exist_ok=True)

    print("Building Part B features from SQLite...")
    features = build_features()

    print("Loading trained churn model...")
    selected = score_priority_subscribers(features)

    selected["risk_band"] = selected[
        "recalculated_probability"
    ].apply(assign_risk_band)

    # Add the subscriber features required by the mock.
    feature_lookup = features.set_index("subscriber_id")

    selected["tenure_months"] = selected[
        "subscriber_id"
    ].map(feature_lookup["tenure_months"])

    selected["n_failed_6m"] = selected[
        "subscriber_id"
    ].map(feature_lookup["n_failed_6m"])

    if selected[
        ["tenure_months", "n_failed_6m"]
    ].isnull().any().any():
        raise ValueError(
            "Missing tenure or failed recharge information."
        )

    print("\nRISK BAND COUNTS")
    print(selected["risk_band"].value_counts().to_string())

    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    print("Building retention policy collection...")
    client, collection = build_policy_collection(
        embedding_model
    )

    if os.getenv("LLM_MODE", "mock").lower() == "mock":
        mock_llm.reset()

    briefs = []
    manual_review = []

    print("\nGenerating retention briefs...")

    for _, row in selected.iterrows():
        subscriber = row.to_dict()

        retrieved = retrieve_policy(
            subscriber,
            embedding_model,
            collection,
        )

        try:
            brief = generate_brief(
                subscriber,
                retrieved,
            )

            validate_consistency(
                brief,
                subscriber,
            )

            briefs.append(brief.model_dump())

            print(
                f"Validated: {subscriber['subscriber_id']} "
                f"({subscriber['risk_band']})"
            )

        except (ValidationError, ValueError, json.JSONDecodeError) as error:
            manual_review.append({
                "subscriber_id": subscriber["subscriber_id"],
                "error": str(error),
            })

            print(
                f"Manual review: {subscriber['subscriber_id']} "
                f"- {error}"
            )

    # Save only validated briefs.
    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        for brief in briefs:
            file.write(
                json.dumps(brief, ensure_ascii=False) + "\n"
            )

    print("\n" + "=" * 55)
    print("TASK 5 RESULTS")
    print("=" * 55)

    print("Priority subscribers:", len(selected))
    print("Validated briefs:", len(briefs))
    print("Manual review:", len(manual_review))

    if briefs:
        actions = pd.Series([
            brief["recommended_action"]
            for brief in briefs
        ])

        print("\nRECOMMENDED ACTION COUNTS")
        print(actions.value_counts().to_string())

    if manual_review:
        print("\nMANUAL REVIEW DETAILS")
        for item in manual_review:
            print(item)

    print("\nSaved:", OUTPUT_FILE)

    if os.getenv("LLM_MODE", "mock").lower() == "mock":
        print(
            "Total mock API calls:",
            mock_llm._state["calls"],
        )

    if len(briefs) != 15:
        raise AssertionError(
            "Not all 15 retention briefs passed validation."
        )

    print("\nSUCCESS: All 15 retention briefs validated!")


if __name__ == "__main__":
    main()
