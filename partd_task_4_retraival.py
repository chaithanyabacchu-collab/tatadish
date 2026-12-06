
"""Part D - Task 4: Policy retrieval, grounding and chunk comparison."""

import os
import re

import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer

import mock_llm
from llm_client import call_llm


POLICY_DIR = "data/policies"
EVAL_FILE = "data/raw/policy_eval.csv"
OUTPUT_FILE = "outputs/policy_retrieval_eval.csv"

MODEL_NAME = "all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.32
FALLBACK = "I don't have enough information to answer that."

# Only these files are used as the policy knowledge base.
POLICY_FILES = [
    "cancellation_policy.txt",
    "plan_change_policy.txt",
    "recharge_and_refund_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
]


def load_documents():
    """Load the five policy documents."""
    documents = []

    for filename in POLICY_FILES:
        path = os.path.join(POLICY_DIR, filename)

        with open(path, "r", encoding="utf-8") as file:
            text = file.read().strip()

        documents.append({
            "filename": filename,
            "text": text,
        })

    return documents


def split_text(text, chunk_size, overlap):
    """Split text into overlapping character chunks."""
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


def build_collection(documents, model, chunk_size, overlap, name):
    """Create an in-memory ChromaDB cosine-similarity collection."""

    client = chromadb.Client()

    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )

    ids = []
    texts = []
    metadatas = []

    for document in documents:
        chunks = split_text(
            document["text"],
            chunk_size,
            overlap,
        )

        for index, chunk in enumerate(chunks):
            ids.append(
                f"{document['filename']}_{index}"
            )
            texts.append(chunk)
            metadatas.append({
                "filename": document["filename"],
                "chunk_index": index,
            })

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    collection.add(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings.tolist(),
    )

    return client, collection, len(texts)


def retrieve(question, collection, model, top_k=3):
    """Retrieve the most relevant policy chunks."""

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    result = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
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
            "distance": float(distance),
            "similarity": 1.0 - float(distance),
        })

    return retrieved


def ask_policy_assistant(question, retrieved):
    """Answer only from retrieved policy context."""

    best_similarity = (
        retrieved[0]["similarity"] if retrieved else -1.0
    )

    # Reject questions whose best retrieved result is below
    # the evaluation threshold.
    if best_similarity < SIMILARITY_THRESHOLD:
        context = ""
    else:
        context = "\n\n".join(
            f"[{item['filename']}] {item['text']}"
            for item in retrieved
        )

    messages = [
        {
            "role": "system",
            "content": """
You are a POLICY ASSISTANT.

Answer using ONLY the supplied policy context.
Do not use outside knowledge or invent policy details.
If the context does not contain enough information,
return exactly:
I don't have enough information to answer that.
""",
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION: {question}"
            ),
        },
    ]

    return call_llm(
        messages,
        temperature=0.0,
        max_tokens=250,
    ).strip()


def keyword_baseline(question, documents):
    """Simple keyword-overlap baseline for comparison."""

    stop_words = {
        "the", "a", "an", "is", "are", "was", "were",
        "what", "when", "how", "can", "i", "my", "do",
        "does", "to", "of", "for", "if", "on", "at",
        "and", "or", "it", "this", "that", "get",
        "will", "me", "we", "company",
    }

    words = set(re.findall(r"\b\w+\b", question.lower()))
    words -= stop_words

    scores = []

    for document in documents:
        content_words = set(
            re.findall(
                r"\b\w+\b",
                document["text"].lower(),
            )
        )

        score = len(words & content_words)
        scores.append((score, document["filename"]))

    scores.sort(reverse=True)

    return scores[0][1] if scores else None


def evaluate_configuration(
    documents,
    evaluation,
    model,
    chunk_size,
    overlap,
    collection_name,
    generate_answers=True,
):
    """Evaluate retrieval and optionally generate grounded answers."""

    client, collection, chunk_count = build_collection(
        documents,
        model,
        chunk_size,
        overlap,
        collection_name,
    )

    records = []

    for _, row in evaluation.iterrows():
        question = row["question"]
        expected_file = row["expected_file"]
        expected_fact = row["expected_fact"]

        retrieved = retrieve(
            question,
            collection,
            model,
            top_k=3,
        )

        filenames = [
            item["filename"] for item in retrieved
        ]

        top1_hit = (
            filenames[0] == expected_file
            if pd.notna(expected_file) else None
        )

        top3_hit = (
            expected_file in filenames
            if pd.notna(expected_file) else None
        )

        best_similarity = (
            retrieved[0]["similarity"] if retrieved else -1.0
        )

        answer = None
        fact_grounded = None

        if generate_answers:
            answer = ask_policy_assistant(
                question,
                retrieved,
            )

            if pd.notna(expected_fact):
                fact_grounded = (
                    str(expected_fact).lower()
                    in answer.lower()
                )
            else:
                fact_grounded = answer == FALLBACK

        records.append({
            "question": question,
            "expected_file": expected_file,
            "expected_fact": expected_fact,
            "top1_file": filenames[0] if filenames else None,
            "top3_files": ";".join(filenames),
            "top1_similarity": best_similarity,
            "top1_hit": top1_hit,
            "top3_hit": top3_hit,
            "answer": answer,
            "fact_grounded": fact_grounded,
        })

    return records, chunk_count


def print_metrics(records, chunk_count, title):
    """Print evaluation metrics."""

    df = pd.DataFrame(records)
    answerable = df[df["expected_file"].notna()]
    unanswerable = df[df["expected_file"].isna()]

    print("\n" + "=" * 55)
    print(title)
    print("=" * 55)

    print("Total chunks:", chunk_count)
    print("Total questions:", len(df))
    print("Answerable questions:", len(answerable))
    print("Unanswerable questions:", len(unanswerable))

    print(
        "Top-1 retrieval:",
        f"{int(answerable['top1_hit'].sum())}/{len(answerable)}",
    )

    print(
        "Top-3 retrieval:",
        f"{int(answerable['top3_hit'].sum())}/{len(answerable)}",
    )

    print(
        "Answerable grounded facts:",
        f"{int(answerable['fact_grounded'].sum())}/{len(answerable)}",
    )

    print(
        "Correct unanswerable fallbacks:",
        f"{int(unanswerable['fact_grounded'].sum())}/{len(unanswerable)}",
    )

    if len(answerable):
        print(
            "Mean answerable similarity:",
            round(answerable["top1_similarity"].mean(), 4),
        )

    return df


def main():
    os.makedirs("outputs", exist_ok=True)

    print("Loading policy documents...")
    documents = load_documents()

    evaluation = pd.read_csv(EVAL_FILE)

    print("Loading embedding model:", MODEL_NAME)
    model = SentenceTransformer(MODEL_NAME)

    # One reset for the complete independent Task 4 evaluation.
    if os.getenv("LLM_MODE", "mock").lower() == "mock":
        mock_llm.reset()

    # Main configuration: 400 / 60.
    main_records, main_chunks = evaluate_configuration(
        documents,
        evaluation,
        model,
        chunk_size=400,
        overlap=60,
        collection_name="policy_400_60",
    )

    main_df = print_metrics(
        main_records,
        main_chunks,
        "MAIN CONFIGURATION: 400 / 60",
    )

    # Smaller configuration: 200 / 30.
    # Run retrieval and answer evaluation for comparison.
    small_records, small_chunks = evaluate_configuration(
        documents,
        evaluation,
        model,
        chunk_size=200,
        overlap=30,
        collection_name="policy_200_30",
    )

    small_df = print_metrics(
        small_records,
        small_chunks,
        "SMALL CHUNKS: 200 / 30",
    )

    # Keyword baseline on the 12 answerable questions.
    answerable = evaluation[
        evaluation["expected_file"].notna()
    ]

    keyword_correct = sum(
        keyword_baseline(row["question"], documents)
        == row["expected_file"]
        for _, row in answerable.iterrows()
    )

    print("\nKEYWORD BASELINE")
    print(
        f"Correct policy files: {keyword_correct}/"
        f"{len(answerable)}"
    )

    # Save main and comparison results together.
    main_df["configuration"] = "400_60"
    small_df["configuration"] = "200_30"

    combined = pd.concat(
        [main_df, small_df],
        ignore_index=True,
    )

    combined.to_csv(OUTPUT_FILE, index=False)

    print("\nSaved evaluation:", OUTPUT_FILE)

    if os.getenv("LLM_MODE", "mock").lower() == "mock":
        print("Total mock API calls:", mock_llm._state["calls"])


if __name__ == "__main__":
    main()
