from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv

load_dotenv()  # reads ANTHROPIC_API_KEY from the .env file

model = ChatAnthropic(model='claude-sonnet-5-5')

result = model.invoke("what is the capital of India")

print(result.content)


# same as ChatOpenAI: invoke() returns an AIMessage, not a plain string
# result.content has the reply text; result.response_metadata has model name, token usage, etc.
