from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model = '')

result = model.invoke("what is the capital of India")

print(result.content)


# like in llm OpenAi the input and output are strings
# here th output has a lot of things in the form of key value pairs   


