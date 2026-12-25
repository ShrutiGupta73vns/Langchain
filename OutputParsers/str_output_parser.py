from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# TinyLlama: small local model, no structured output support (already downloaded)
llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
        max_new_tokens=150,
        return_full_text=False,  # only the reply, not the prompt again
    ),
)
model = ChatHuggingFace(llm=llm)

parser = StrOutputParser()


# ---------------------------------------------------------------
# Example 1: without vs with the parser
# ---------------------------------------------------------------

result = model.invoke("What is the capital of India? Answer in one sentence.")
print(type(result))              # AIMessage -> you have to write result.content

text = parser.invoke(result)     # the parser pulls out just the text
print(isinstance(text, str))     # True: it's a plain string
print(text)
print()


# ---------------------------------------------------------------
# Example 2: in a chain with the | (pipe) symbol
# prompt -> model -> parser, each step's output goes into the next
# ---------------------------------------------------------------

template = PromptTemplate(
    template='Explain {topic} in one simple sentence.',
    input_variables=['topic'],
)

chain = template | model | parser

result = chain.invoke({'topic': 'black holes'})
print(result)                    # already a plain string, no .content needed
print()


# ---------------------------------------------------------------
# Example 3: two steps chained together
# step 1 writes a short report, step 2 summarises it
# the parser turns step 1's AIMessage into text so it can fill step 2's prompt
# ---------------------------------------------------------------

template1 = PromptTemplate(
    template='Write a short report on {topic} in 4 sentences.',
    input_variables=['topic'],
)

# small models follow the instruction better when it comes AFTER the long text
template2 = PromptTemplate(
    template='Here is a text:\n\n{text}\n\nWrite a one-sentence summary of the text above. Reply with only that one sentence.',
    input_variables=['text'],
)

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic': 'solar energy'})
print(result)


# StrOutputParser: AIMessage in -> plain string out (same as result.content)
# its real use is in chains, so you don't need .content between steps
