import sys

from langchain_ollama import ChatOllama

model_parameters = sys.argv[1] if len(sys.argv) > 1 else "4"
model_name = f"qwen3.5:{model_parameters}b"

llm = ChatOllama(model=model_name)

prompt = "Explain what is RAG like I'm 5 years old, 7 sentences max."
print(f"Model {model_name} is generating the response...\n")

response = llm.invoke(prompt)

metadata = response.response_metadata

tokens_generated = metadata.get("eval_count", 0)
generation_time_ns = metadata.get("eval_duration", 0)

generation_time_sec = generation_time_ns / 1e9

if generation_time_sec > 0:
    tps = tokens_generated / generation_time_sec
else:
    tps = 0

print("Qwen answer:")
print(response.content)

print("\n" + "="*40)
print("Ollama Metrics:")
print(f"Tokens generated: {tokens_generated}")
print(f"Generation time: {generation_time_sec}")
print(f"TPS: {tps}")
print("="*40 + "\n")