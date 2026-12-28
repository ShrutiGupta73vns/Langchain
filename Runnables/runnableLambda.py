import sys
sys.stdout.reconfigure(encoding='utf-8')  # lets the Windows terminal print emojis the model may add

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableLambda

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')
parser = StrOutputParser()

prompt = PromptTemplate(
    template='Write a short joke about {topic}. Return only the joke.',
    input_variables=['topic']
)


# A normal Python function: no LLM, just counts words
def word_count(text):
    return len(text.split())


# Step 1: prompt → llm → parser gives the joke (a string)
joke_chain = RunnableSequence(prompt, model, parser)

# Step 2: both branches get the same joke
# - 'joke': RunnablePassthrough keeps the joke as it is
# - 'word_count': RunnableLambda turns our Python function into a chain step
parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count),
})

final_chain = RunnableSequence(joke_chain, parallel_chain)

result = final_chain.invoke({'topic': 'AI'})   # → {'joke': '...', 'word_count': 12}

print('Joke:\n', result['joke'])
print('\nWord count:', result['word_count'])
