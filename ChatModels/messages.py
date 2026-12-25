from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# open-source model running on your computer (already downloaded, no API key needed)
llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
        max_new_tokens=100,
        return_full_text=False,  # only return the new reply, not the prompt again
    ),
)

model = ChatHuggingFace(llm=llm)

# the three message types:
# SystemMessage -> instructions for the model's behaviour (set once, at the start)
# HumanMessage  -> what the user says
# AIMessage     -> what the model replied
messages = [
    SystemMessage(content='You are a helpful assistant. Answer in one short sentence.'),
    HumanMessage(content='What is the capital of India?'),
]

result = model.invoke(messages)  # the reply comes back as an AIMessage

# save the reply in the history, so the model remembers it on the next turn
messages.append(AIMessage(content=result.content))

for message in messages:
    print(f"{type(message).__name__}: {message.content}")
