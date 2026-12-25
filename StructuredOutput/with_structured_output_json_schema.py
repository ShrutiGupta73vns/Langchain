import json
from pathlib import Path

from langchain_ollama import ChatOllama

# open-source Llama 3.2 (3B) running locally through Ollama, no API key needed
# (Ollama must be running: open the Ollama app first)
model = ChatOllama(model='llama3.2', temperature=0)


# schema: loaded from json_schema.json (same folder as this file)
schema_path = Path(__file__).parent / 'json_schema.json'

with open(schema_path) as f:
    review_schema = json.load(f)   # json.load turns the file into a Python dict


structured_model = model.with_structured_output(review_schema)

result = structured_model.invoke("""Analyse this product review.

Review: I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it's an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches. The 200MP camera is stunning, especially in night mode.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung's One UI still comes with bloatware - why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Review by Shruti Sharma""")

print(result)
print(type(result))         # a plain dict, like TypedDict
print()
print("Name:", result.get('name'))          # .get() because optional keys might be missing
print("Sentiment:", result['sentiment'])
print("Summary:", result['summary'])
print("Key themes:", result['key_themes'])
print("Pros:", result.get('pros'))
print("Cons:", result.get('cons'))


# TypedDict vs Pydantic vs JSON Schema:
# TypedDict   -> schema written in Python, result is a dict, types not checked
# Pydantic    -> schema written in Python, result is an object, types checked
# JSON Schema -> schema in a .json file (any language can read it), result is a dict, types not checked
