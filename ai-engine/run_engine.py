from system_prompt import SYSTEM_PROMPT

from ai_engine.exceptions import ProviderError
from ai_engine.schemas import ChatMessage
from ai_engine.providers.ollama import OllamaProvider


provider = OllamaProvider()

try:
    question = input("You: ").strip()

except (KeyboardInterrupt, EOFError):
    print("\nConversation cancelled.")
    raise SystemExit(0)

if not question:
    print("Please enter a question.")
    raise SystemExit(1)

messages = [
    ChatMessage(
        role="system",
        content=SYSTEM_PROMPT
    ),
    ChatMessage(
        role="user",
        content=question
    )
]

try:
    result = provider.chat(messages)

except ProviderError as error:
    print(f"\nError code: {error.code}")
    print(f"NeuroRepair: {error}")
    raise SystemExit(1)

print("\nNeuroRepair:")
print(result.answer)

total_tokens = (
    result.input_tokens + result.output_tokens
)

speed = (
    result.output_tokens / result.generation_time
    if result.generation_time > 0
    else 0
)

print("\n--- Performance Metrics ---")

print(f"Model: {result.model}")
print(f"Input tokens: {result.input_tokens}")
print(f"Output tokens: {result.output_tokens}")
print(f"Total tokens: {total_tokens}")
print(f"Total time: {result.total_time:.2f} seconds")
print(f"Loading time: {result.load_time:.2f} seconds")
print(f"Generation speed: {speed:.2f} tokens/sec")
print(f"Done: {result.done}")
print(f"Finish reason: {result.done_reason}")

if result.done_reason == "length":
    print("Warning: Response may have been truncated.")