from langchain_huggingface import HuggingFaceEmbeddings

# Runs on your own computer: no API key or credits needed.
# The first run downloads the model (~90 MB) into the Hugging Face cache.
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

# embed a single piece of text (e.g. a user's query)
result = embedding.embed_query("Delhi is the capital of India")

print(result[:5])   # first 5 numbers, the full vector is long
print(len(result))  # 384 numbers: all-MiniLM-L6-v2 always gives 384


# embed several texts at once (e.g. documents to store in a vector database)
documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France",
]

doc_results = embedding.embed_documents(documents)

print(len(doc_results))     # 3 vectors, one per document
print(len(doc_results[0]))  # 384 numbers each


# same methods as OpenAIEmbeddings (embed_query / embed_documents),
# so you can swap one for the other without changing the rest of your code
# unlike OpenAI, the vector size is fixed by the model (no dimensions option)
