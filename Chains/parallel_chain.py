from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableParallel
from langchain_ollama import ChatOllama

# two different local models through Ollama (open the Ollama app first)
model1 = ChatOllama(model='gemma3:1b')
model2 = ChatOllama(model='llama3.2')

parser = StrOutputParser()

# branch A: list the advantages
prompt_pros = PromptTemplate(
    template='List 3 short advantages of {topic}. Only the list, no introduction.',
    input_variables=['topic'],
)

# branch B: list the disadvantages
prompt_cons = PromptTemplate(
    template='List 3 short disadvantages of {topic}. Only the list, no introduction.',
    input_variables=['topic'],
)

# final step: combine both lists into one verdict
prompt_verdict = PromptTemplate(
    template=(
        'Advantages:\n{pros}\n\n'
        'Disadvantages:\n{cons}\n\n'
        'Using the lists above, write a 2-sentence balanced verdict.'
    ),
    input_variables=['pros', 'cons'],
)


# RunnableParallel: both branches get the SAME input ({'topic': ...}) and run at the same time
# the result is a dict, one key per branch: {'pros': '...', 'cons': '...'}
parallel_chain = RunnableParallel({
    'pros': prompt_pros | model1 | parser,
    'cons': prompt_cons | model2 | parser,
})

# that dict fills {pros} and {cons} in the final prompt
merge_chain = prompt_verdict | model1 | parser

chain = parallel_chain | merge_chain

result = chain.invoke({'topic': 'working from home'})

print(result)
print()

chain.get_graph().print_ascii()


# to see the two branches on their own, run just the parallel part:
#   print(parallel_chain.invoke({'topic': 'working from home'}))
