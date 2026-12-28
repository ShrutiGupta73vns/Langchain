# LLMChain is the OLD way to build chains (now in langchain_classic).
# It's shown here because it's how chains started; today you'd write prompt | model | parser
from langchain_classic.chains import LLMChain
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

# Gemma 3 (1B) running locally through Ollama (open the Ollama app first)
model = ChatOllama(model='gemma3:1b')

prompt = PromptTemplate(
    template='Suggest a catchy title for a blog post about {topic}. Give only the title.',
    input_variables=['topic'],
)

# the chain joins the prompt and the model into one object
chain = LLMChain(llm=model, prompt=prompt)

topic = input('Enter a topic: ')

# one call does it all: fills the prompt, calls the model, gets the text
result = chain.invoke({'topic': topic})

print(result)            # a dict: {'topic': '...', 'text': '...'}
print('Title:', result['text'])


# compare with manual_flow.py:
#   manual:   prompt.format(...) -> model.invoke(...) -> response.content   (3 steps by hand)
#   LLMChain: chain.invoke(...)                                             (1 step)
