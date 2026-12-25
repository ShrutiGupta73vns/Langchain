import json
import re
from typing import TypedDict, get_type_hints

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# open-source model running on your computer (already downloaded, no API key needed)
llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
        max_new_tokens=120,
        return_full_text=False,
        do_sample=True,
        temperature=0.3,
    ),
)

model = ChatHuggingFace(llm=llm)


# 1. the TypedDict describes the shape of the output we want
class Review(TypedDict):
    summary: str
    sentiment: str  # "positive", "negative" or "mixed"


# NOTE: with OpenAI / Anthropic / Gemini you would just write
#     structured_model = model.with_structured_output(Review)
#     result = structured_model.invoke(review)
# Small local models like TinyLlama don't support that (no tool calling),
# so here we ask for JSON in the prompt and check the reply ourselves.

system_prompt = SystemMessage(content=(
    'You extract information from product reviews. '
    'Reply with ONLY a JSON object, no other text, in exactly this format:\n'
    '{"summary": "<one short sentence>", "sentiment": "<positive, negative or mixed>"}\n\n'
    'Example review: The food was cold and the waiter was rude.\n'
    'Example reply: {"summary": "Cold food and rude service.", "sentiment": "negative"}'
))


def parse_review(text: str) -> Review | None:
    """Pull the JSON object out of the model's reply and check it matches Review."""
    match = re.search(r'\{.*?\}', text, re.DOTALL)  # small models often add text around the JSON
    if not match:
        return None
    try:
        data = json.loads(match.group())
    except json.JSONDecodeError:
        return None
    # every key from the TypedDict must be there, with the right type
    for key, key_type in get_type_hints(Review).items():
        if not isinstance(data.get(key), key_type):
            return None
    return Review(**{key: data[key] for key in get_type_hints(Review)})


def get_structured_review(review: str, attempts: int = 3) -> Review | None:
    for _ in range(attempts):  # small models don't always follow the format, so retry
        reply = model.invoke([system_prompt, HumanMessage(content='Review: ' + review)])
        result = parse_review(reply.content)
        if result is not None:
            return result
    return None


review = "The battery lasts two full days but the screen is too dim outdoors."

result = get_structured_review(review)

print(result)
if result is not None:
    print(type(result))         # a normal dict
    print(result['summary'])
    print(result['sentiment'])
else:
    print("The model didn't return valid JSON. Try running it again.")
