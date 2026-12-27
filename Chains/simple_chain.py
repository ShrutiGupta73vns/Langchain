from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')

prompt = PromptTemplate(
    template='Give me 3 interesting facts about {topic}.',
    input_variables=['topic'],
)

parser = StrOutputParser()


# a chain joins steps with | (pipe): each step's output becomes the next step's input
#   prompt  -> fills {topic}, gives a prompt
#   model   -> reads the prompt, gives an AIMessage
#   parser  -> pulls the text out, gives a string
chain = prompt | model | parser

result = chain.invoke({'topic': 'octopuses'})

print(result)
print()

# draw the chain as a diagram in the terminal (needs: pip install grandalf)
chain.get_graph().print_ascii()  


# without a chain, the same thing takes three separate calls:
#   filled_prompt = prompt.invoke({'topic': 'octopuses'})
#   reply = model.invoke(filled_prompt)
#   result = parser.invoke(reply)
