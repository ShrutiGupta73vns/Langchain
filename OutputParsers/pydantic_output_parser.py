from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

# Gemma 3 (1B) running locally through Ollama: no structured output support,
# so we use an output parser (Ollama must be running: open the Ollama app first)
model = ChatOllama(model='gemma3:1b')


# 1. the schema: a Pydantic model, so we choose the keys AND their types
class Movie(BaseModel):
    title: str = Field(description='The name of the movie')
    release_year: int = Field(gt=1900, lt=2030, description='The year the movie came out')
    rating: float = Field(ge=0, le=10, description='Rating out of 10')
    genres: list[str] = Field(description='The genres of the movie')


parser = PydanticOutputParser(pydantic_object=Movie)

# the parser turns the Pydantic model into instructions for the model
print(parser.get_format_instructions())
print()


# 2. the prompt
# small models tend to copy the schema back instead of filling it in,
# so the last line shows what a filled-in answer looks like
template = PromptTemplate(
    template=(
        'Recommend one well-known {genre} movie.\n\n'
        '{format_instruction}\n\n'
        'Do not return the schema. Return the movie data, for example:\n'
        '{{"title": "Some Movie", "release_year": 2001, "rating": 7.5, "genres": ["Drama"]}}'
    ),
    input_variables=['genre'],
    partial_variables={'format_instruction': parser.get_format_instructions()},
)


# 3. the chain
chain = template | model | parser

result = chain.invoke({'genre': 'science fiction'})

print(result)
print(type(result))             # a Movie object, not a dict
print(result.title)             # dot notation
print(result.release_year + 1)  # it's a real int, so maths works
print(result.model_dump())      # turn it into a dict if needed


# PydanticOutputParser: like StructuredOutputParser, but the values are CHECKED
# - "2014" (text) is converted to 2014 (int) automatically
# - a rating of 15 or a year of 1800 breaks the Field rules -> error instead of bad data
