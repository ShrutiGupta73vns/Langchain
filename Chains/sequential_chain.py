from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')

parser = StrOutputParser()

# step 1: explain the topic
prompt1 = PromptTemplate(
    template='Explain {topic} to a beginner in one short paragraph.',
    input_variables=['topic'],
)

# step 2: turn that explanation into quiz questions
# (instruction after the text: small models follow it better)
prompt2 = PromptTemplate(
    template='Here is an explanation:\n\n{text}\n\nWrite 3 short quiz questions based on the explanation above.',
    input_variables=['text'],
)


# a sequential chain: the output of step 1 becomes the input of step 2
#   prompt1 -> model -> parser   gives the explanation (a string)
#   prompt2 -> model -> parser   that string fills {text}, gives the quiz
chain = prompt1 | model | parser | prompt2 | model | parser

result = chain.invoke({'topic': 'photosynthesis'})

print(result)
print()

chain.get_graph().print_ascii()


# how does the string reach {text}?
# prompt2 has only one blank, so LangChain puts the incoming string into it automatically
