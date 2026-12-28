import sys
sys.stdout.reconfigure(encoding='utf-8')  # lets the Windows terminal print emojis the model may add

from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableBranch, RunnablePassthrough

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')
parser = StrOutputParser()

prompt_explain = PromptTemplate(
    template='Explain {topic} to a beginner.',
    input_variables=['topic']
)

prompt_bullets = PromptTemplate(
    template='{text}\n\nRewrite the text above as exactly 3 short bullet points.',
    input_variables=['text']
)

# Step 1: generate an explanation (a string)
explain_chain = RunnableSequence(prompt_explain, model, parser)

# Step 2: RunnableBranch picks ONE path, like if / else
# - (condition, chain) pairs are checked in order; the first True one runs
# - the last item (no condition) is the default, the "else"
branch_chain = RunnableBranch(
    (lambda text: len(text.split()) > 50, RunnableSequence(prompt_bullets, model, parser)),  # long → 3 bullets
    RunnablePassthrough(),                                                                     # short → keep as is
)

final_chain = RunnableSequence(explain_chain, branch_chain)

print(final_chain.invoke({'topic': 'how a rainbow forms'}))
