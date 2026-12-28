import sys
sys.stdout.reconfigure(encoding='utf-8')  # lets the Windows terminal print emojis the model may add

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')
parser = StrOutputParser()

prompt_dish = PromptTemplate(
    template='Name one famous dish from {country} and describe it in 2 sentences.',
    input_variables=['country']
)

prompt_tip = PromptTemplate(
    template='Give one short travel tip for someone visiting {country}.',
    input_variables=['country']
)

# RunnableParallel runs both chains on the SAME input at the same time
# and returns a dict: {'dish': ..., 'tip': ...}
parallel_chain = RunnableParallel({
    'dish': RunnableSequence(prompt_dish, model, parser),
    'tip': RunnableSequence(prompt_tip, model, parser),
})

result = parallel_chain.invoke({'country': 'Japan'})

print('Famous dish:\n', result['dish'])
print('\nTravel tip:\n', result['tip'])
