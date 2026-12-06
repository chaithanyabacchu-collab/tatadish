
import mock_llm

mock_llm.reset()

payload = {
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Hello"}],
    "temperature": 0.0,
    "max_tokens": 300
}

r1 = mock_llm.post(
    mock_llm.URL,
    headers={"Content-Type": "application/json"},
    json=payload
)
print("Missing authorization:", r1.status_code)

r2 = mock_llm.post(
    "https://wrong-url.example/chat",
    headers={"Authorization": "Bearer test"},
    json=payload
)
print("Wrong URL:", r2.status_code)
