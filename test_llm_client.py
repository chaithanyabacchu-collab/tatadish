
"""Basic tests for the offline LLM client."""

import mock_llm
from llm_client import call_llm


# Test 1: Normal request
mock_llm.reset()

messages = [
    {"role": "user", "content": "Hello"}
]

print("Test 1 - Normal response:")
print(call_llm(messages))


# Test 2: Token limit
mock_llm.reset()

print("\nTest 2 - Token limit:")
print(call_llm(messages, max_tokens=3))


# Test 3: No memory
mock_llm.reset()

print("\nTest 3 - No memory:")
print(call_llm([
    {"role": "user", "content": "What is my name?"}
]))


# Test 4: Conversation memory in messages
mock_llm.reset()

print("\nTest 4 - Conversation history:")
print(call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Nice to meet you, Asha."},
    {"role": "user", "content": "What is my name?"}
]))
