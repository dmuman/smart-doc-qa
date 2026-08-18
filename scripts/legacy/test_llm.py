from langchain_ollama import OllamaLLM

llm = OllamaLLM(model="qwen3.5:9b")

print("Model is thinking...\n")

prompt = "Explain what is RAG like I'm 5 years old, 7 sentences max."
response = llm.invoke(prompt)

print("Qwen answer:")
print(response)