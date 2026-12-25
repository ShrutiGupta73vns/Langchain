from typing import TypedDict

from langchain_ollama import ChatOllama

# open-source Llama 3.2 (3B) running locally through Ollama, no API key needed
# (Ollama must be running: it starts automatically when you open the Ollama app)
model = ChatOllama(model='llama3.2', temperature=0)


# schema
class Review(TypedDict):

    summary: str
    sentiment: str


structured_model = model.with_structured_output(Review)

# small local models need to be told what to do with the text (OpenAI works it out without this line)
result = structured_model.invoke("""Analyse this product review.

Review: The hardware is great, but the software feels bloated. There are too many pre-installed apps that I can't remove. Also, the UI looks outdated compared to other brands. Hoping for a software update to fix this.""")

print(result)
print(result['summary'])
print(result['sentiment'])
