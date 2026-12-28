from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')

prompt = PromptTemplate(
    template='Suggest a catchy title for a blog post about {topic}. Give only the title.',
    input_variables=['topic'],
)


# everything done by hand, one step at a time:

# step 1: take input from the user
topic = input('Enter a topic: ')

# step 2: fill the prompt ourselves
formatted_prompt = prompt.format(topic=topic)
print('Prompt sent to the model:', formatted_prompt)

# step 3: call the model ourselves
response = model.invoke(formatted_prompt)

# step 4: pull the text out ourselves
print('Title:', response.content)


# every step is written out separately, and we pass each result to the next step manually.
# fine for 1 step, but with many steps this gets long and repetitive.
