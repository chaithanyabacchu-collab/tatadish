
import mock_llm
from llm_client import call_llm

mock_llm.reset()

original_post = mock_llm.post
post_count = 0

def counted_post(*args, **kwargs):
    global post_count
    post_count += 1
    return original_post(*args, **kwargs)

mock_llm.post = counted_post

messages = [{"role": "user", "content": "Hello"}]

for i in range(30):
    call_llm(messages)

print("Successful requests:", 30)
print("Total API calls:", post_count)

mock_llm.post = original_post
