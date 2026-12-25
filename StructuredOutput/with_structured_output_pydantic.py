from typing import Literal, Optional

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

# open-source Llama 3.2 (3B) running locally through Ollama, no API key needed
# (Ollama must be running: open the Ollama app first)
model = ChatOllama(model='llama3.2', temperature=0)


# schema: same idea as the TypedDict version, but written as a Pydantic model
class Review(BaseModel):

    # required fields: the model must always fill these
    key_themes: list[str] = Field(description="The main topics discussed in the review, as a list")
    summary: str = Field(description="A brief summary of the review")

    # Literal: the value must be exactly one of these, anything else is rejected
    sentiment: Literal["positive", "negative", "mixed"] = Field(description="The overall sentiment of the review")

    # Optional: the value can be missing (None) if the review doesn't mention it
    pros: Optional[list[str]] = Field(default=None, description="The good points mentioned in the review")
    cons: Optional[list[str]] = Field(default=None, description="The bad points mentioned in the review")
    name: Optional[str] = Field(default=None, description="The name of the person who wrote the review")


structured_model = model.with_structured_output(Review)

result = structured_model.invoke("""Analyse this product review.

Review: I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it's an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a great touch for note-taking and quick sketches. The 200MP camera is stunning, especially in night mode.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung's One UI still comes with bloatware - why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Review by Shruti Sharma""")

print(result)
print(type(result))         # a Review object, not a dict
print()
print("Name:", result.name)
print("Sentiment:", result.sentiment)
print("Summary:", result.summary)
print("Key themes:", result.key_themes)
print("Pros:", result.pros)
print("Cons:", result.cons)
print()
print(result.model_dump())  # turn it into a normal dict if you need one


# TypedDict vs Pydantic:
# TypedDict -> result is a dict, result['summary'], types are only hints (not checked)
# Pydantic  -> result is an object, result.summary, types are checked and wrong data raises an error
#
# Optional[X] = Field(default=None) -> the field may be left out; it becomes None
# Literal["a", "b"]                 -> only these exact values are allowed
# list[str]                         -> a list of strings
