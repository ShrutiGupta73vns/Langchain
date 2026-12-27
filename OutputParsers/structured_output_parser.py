# in LangChain 1.x this parser moved to langchain_classic
# (older tutorials use: from langchain.output_parsers import ...)
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

# Gemma 3 (1B) running locally through Ollama: no structured output support,
# so we use an output parser (Ollama must be running: open the Ollama app first)
model = ChatOllama(model='gemma3:1b')


# 1. the schema: unlike JsonOutputParser, WE choose the keys
schema = [
    ResponseSchema(name='country', description='The country the city is in'),
    ResponseSchema(name='famous_food', description='One food the city is famous for'),
    ResponseSchema(name='best_time_to_visit', description='The best months to visit the city'),
]

parser = StructuredOutputParser.from_response_schemas(schema)

# the parser turns the schema into instructions for the model
print(parser.get_format_instructions())
print()


# 2. the prompt: {city} is filled at invoke time, {format_instruction} once here
template = PromptTemplate(
    template='Tell me about the city of {city}.\n\n{format_instruction}',
    input_variables=['city'],
    partial_variables={'format_instruction': parser.get_format_instructions()},
)


# 3. the chain
chain = template | model | parser

result = chain.invoke({'city': 'Jaipur'})

print(result)
print(type(result))                 # dict
print(result['famous_food'])        # always these exact keys


# StructuredOutputParser vs JsonOutputParser:
# JsonOutputParser       -> model chooses the keys
# StructuredOutputParser -> you choose the keys with ResponseSchema
# Limitation: no type checking (every value is just text) -> PydanticOutputParser fixes that
