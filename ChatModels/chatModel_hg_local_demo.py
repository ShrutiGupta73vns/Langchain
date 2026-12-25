from langchain_huggingface import ChatHuggingFace, HuggingFacePipeline

# Runs the model on your own computer: no API token or credits needed.
# The first run downloads the model (~2.2 GB) into the Hugging Face cache.
llm = HuggingFacePipeline.from_model_id(
    model_id='TinyLlama/TinyLlama-1.1B-Chat-v1.0',
    task='text-generation',
    pipeline_kwargs=dict(
        temperature=0.5,
        max_new_tokens=100,
    ),
)

model = ChatHuggingFace(llm=llm)

result = model.invoke("how many states are in India")

print(result.content)
