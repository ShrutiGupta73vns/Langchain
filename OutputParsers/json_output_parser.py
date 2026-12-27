from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

# Gemma 3 (1B) running locally through Ollama: no structured output support,
# so we use an output parser (Ollama must be running: open the Ollama app first)
model = ChatOllama(model='gemma3:1b')

parser = JsonOutputParser()

# the parser writes the "reply in JSON" instruction for us
print(parser.get_format_instructions())
print()


# {format_instruction} is filled in once, here, with partial_variables
# so when we invoke, we only pass the normal input
template = PromptTemplate(
    template='Give me the name, age and city of a fictional person.\n\n{format_instruction}',
    input_variables=[],
    partial_variables={'format_instruction': parser.get_format_instructions()},
)

# without a chain: three separate steps
prompt = template.invoke({})
result = model.invoke(prompt)
final_result = parser.parse(result.content)

print(final_result)
print(type(final_result))   # dict
print(final_result['name'])
print()


# with a chain: same thing in one line
chain = template | model | parser

final_result = chain.invoke({})
print(final_result)


# JsonOutputParser: model's text reply -> Python dict
# - you can't choose the keys: the model decides the structure (no schema)
# - for fixed keys, use StructuredOutputParser or PydanticOutputParser
