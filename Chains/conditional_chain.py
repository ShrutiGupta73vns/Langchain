from typing import Literal

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')                                  # writes the replies
classifier_model = ChatOllama(model='gemma3:1b', temperature=0)        # sorts the messages (temperature 0 = same answer every time)


# ---------------------------------------------------------------
# step 1: classify the customer's message
# ---------------------------------------------------------------

class MessageType(BaseModel):
    type: Literal['complaint', 'question', 'praise'] = Field(description='What kind of message the customer sent')


# the classification must be reliable, or the wrong branch runs.
# gemma3:1b with PydanticOutputParser sometimes replied just "question" (not JSON) and crashed.
# method='json_schema' uses Ollama's JSON mode instead: Ollama forces the reply to match
# the schema, so it always returns valid JSON (no tool calling needed)
prompt_classify = PromptTemplate.from_template(
    'Classify the customer message into one category:\n'
    '- complaint: the customer is unhappy about something\n'
    '- question: the customer is asking for information\n'
    '- praise: the customer is happy and says something nice\n\n'
    'Customer message: {message}'
)

classifier_chain = prompt_classify | classifier_model.with_structured_output(MessageType, method='json_schema')   # gives a MessageType object


# ---------------------------------------------------------------
# step 2: one reply chain per message type
# ---------------------------------------------------------------

parser = StrOutputParser()

complaint_chain = PromptTemplate.from_template(
    'Customer complaint: {message}\n\nWrite a polite apology and offer to help fix it. '
    'Reply in 2 sentences, with only the reply itself.'
) | model | parser

question_chain = PromptTemplate.from_template(
    'Customer question: {message}\n\nWrite a helpful answer. '
    'Reply in 2 sentences, with only the reply itself.'
) | model | parser

praise_chain = PromptTemplate.from_template(
    'Customer praise: {message}\n\nWrite a warm thank-you reply. '
    'Reply in 2 sentences, with only the reply itself.'
) | model | parser


# ---------------------------------------------------------------
# step 3: RunnableBranch picks ONE chain based on a condition
# ---------------------------------------------------------------

# each (condition, chain) pair is checked in order; the first True condition wins
# the last item has no condition: it's the default, used when nothing matched
#  THE FORMAT HERE IS THAT WE SEND TUPPLES, (CONSITION, CHAIN) TO THE RUNNABLE BRANCH


branch_chain = RunnableBranch(
    (lambda x: x['type'].type == 'complaint', complaint_chain),
    (lambda x: x['type'].type == 'question', question_chain),
    (lambda x: x['type'].type == 'praise', praise_chain),
    RunnableLambda(lambda x: "Sorry, we couldn't understand your message."),  # RunnableLambda: a normal function as a chain step
)


# the reply chains need the ORIGINAL message, not just the type.
# RunnablePassthrough.assign keeps the input and adds a new key to it:
#   {'message': '...'}  ->  {'message': '...', 'type': MessageType(type='complaint')}
classify_step = RunnablePassthrough.assign(type=classifier_chain)

chain = classify_step | branch_chain


messages = [
    'My order arrived broken and nobody answers my emails.',
    'Do you deliver to Pune, and how long does it take?',
    'The new headphones sound amazing, thank you!',
]

for message in messages:
    # same as chain.invoke({'message': message}), split in two so we can print the type
    classified = classify_step.invoke({'message': message})
    reply = branch_chain.invoke(classified)

    print('Message:', message)
    print('Type:   ', classified['type'].type)
    print('Reply:  ', reply)
    print('-' * 60)

chain.get_graph().print_ascii()
