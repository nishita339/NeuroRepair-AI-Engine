import httpx
from system_prompt import SYSTEM_PROMPT

url = "http://127.0.0.1:11434/api/chat"
question = input("You: ")

payload = {
    "model": "qwen2.5:7b-instruct-q4_K_M",
    "messages": [
        {
        "role": "system",
        "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": question
        }
    ],
    "stream": False,
    "options": {
        "num_ctx": 4096
    }
}

response = httpx.post(
    url,
    json=payload,
    timeout=120.0
)

response.raise_for_status()

data = response.json()

answer = data["message"]["content"]

print("\nAI Answer:")
print(answer)

input_tokens = data["prompt_eval_count"]
output_tokens = data["eval_count"]

total_tokens = input_tokens + output_tokens

total_time = data["total_duration"] / 1e9
load_time = data["load_duration"] / 1e9
generation_time = data["eval_duration"] / 1e9

speed = (
    output_tokens / generation_time
    if generation_time > 0
    else 0
)

print("\n--- Performance Metrics ---")

print(f"Input tokens: {input_tokens}")
print(f"Output tokens: {output_tokens}")
print(f"Total tokens: {total_tokens}")
print(f"Total time: {total_time:.2f} seconds")
print(f"Model loading time: {load_time:.2f} seconds")
print(f"Generation speed: {speed:.2f} tokens/sec")