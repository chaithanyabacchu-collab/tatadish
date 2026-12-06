
"""Reliable client for the offline mock LLM and configurable live API."""

import os
import time
import warnings

import mock_llm

BASE_DELAY = 0.05
MAX_RETRIES = 3

MOCK_URL = mock_llm.URL
LIVE_URL = os.getenv(
    "LLM_URL",
    "https://openrouter.ai/api/v1/chat/completions"
)


def call_llm(messages, temperature=0.0, max_tokens=300):
    """
    Send chat messages to the mock or live API.

    Retries HTTP 429 responses up to three times with exponential
    backoff. Returns generated text for HTTP 200 responses.
    Raises RuntimeError for unsuccessful HTTP responses.
    """
    mode = os.getenv("LLM_MODE", "mock").lower()

    if mode == "live":
        import requests

        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError(
                "LLM_API_KEY environment variable is required in live mode."
            )

        url = LIVE_URL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        post_function = requests.post

    elif mode == "mock":
        url = MOCK_URL
        headers = {
            "Authorization": "Bearer offline-mock-token",
            "Content-Type": "application/json"
        }
        post_function = mock_llm.post

    else:
        raise ValueError(
            "Invalid LLM_MODE. Choose 'mock' or 'live'."
        )

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens
    }

    for attempt in range(MAX_RETRIES + 1):
        response = post_function(
            url,
            headers=headers,
            json=payload
        )

        if response.status_code == 200:
            result = response.json()
            choice = result["choices"][0]

            if choice.get("finish_reason") == "length":
                warnings.warn(
                    "LLM response was truncated because it reached "
                    "the max_tokens limit.",
                    RuntimeWarning
                )

            return choice["message"]["content"]

        if response.status_code == 429:
            if attempt < MAX_RETRIES:
                delay = BASE_DELAY * (2 ** attempt)
                time.sleep(delay)
                continue

            raise RuntimeError(
                "LLM rate limit exceeded after "
                f"{MAX_RETRIES} retries."
            )

        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"LLM request failed with HTTP {response.status_code}: "
                f"{response.text}"
            )

        raise RuntimeError(
            f"Unexpected LLM HTTP status {response.status_code}: "
            f"{response.text}"
        )

    raise RuntimeError("LLM request failed unexpectedly.")
