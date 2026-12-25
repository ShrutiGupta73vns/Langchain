from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()  # reads OPENAI_API_KEY from the .env file

embedding = OpenAIEmbeddings(model='text-embedding-3-small', dimensions=32)

# embed a single piece of text (e.g. a user's query)
result = embedding.embed_query("Delhi is the capital of India")

print(result)
print(len(result))  # 32 numbers, because dimensions=32


# embed several texts at once (e.g. documents to store in a vector database)
documents = [
    "Delhi is the capital of India",
    "Kolkata is the capital of West Bengal",
    "Paris is the capital of France",
]

doc_results = embedding.embed_documents(documents)

print(len(doc_results))     # 3 vectors, one per document
print(len(doc_results[0]))  # 32 numbers each


# embeddings turn text into a list of numbers (a vector)
# texts with similar meaning get vectors that are close to each other
# dimensions sets the vector length: smaller is cheaper to store, larger keeps more meaning
