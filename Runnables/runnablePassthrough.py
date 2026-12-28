import sys
sys.stdout.reconfigure(encoding='utf-8')  # lets the Windows terminal print emojis the model may add

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')
parser = StrOutputParser()

prompt_joke = PromptTemplate(
    template='Write a short joke about {topic}. Return only the joke.',
    input_variables=['topic']
)

prompt_explain = PromptTemplate(
    template='Explain this joke in 2 sentences:\n{text}',
    input_variables=['text']
)

# Step 1: generate the joke (output is a plain string)
joke_chain = RunnableSequence(prompt_joke, model, parser)

# Step 2: two branches get the SAME joke string
# - 'joke': RunnablePassthrough returns its input unchanged, so we keep the joke itself
# - 'explanation': a sequential chain that explains the joke
parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'explanation': RunnableSequence(prompt_explain, model, parser),
})

final_chain = RunnableSequence(joke_chain, parallel_chain)

result = final_chain.invoke({'topic': 'cricket'})   # → {'joke': '...', 'explanation': '...'}

print('Joke:\n', result['joke'])
print('\nExplanation:\n', result['explanation'])
