from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity

# same local model as embedding_hf_local_demo.py (already downloaded, no API key needed)
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers.",
]

query = "tell me about bumrah"

# 1. turn the documents and the query into vectors
doc_embeddings = embedding.embed_documents(documents)  # 5 vectors of 384 numbers
query_embedding = embedding.embed_query(query)         # 1 vector of 384 numbers

# 2. compare the query with every document
# cosine_similarity expects 2D lists, so the query goes inside [ ]
# [0] takes the single row out: one score per document
scores = cosine_similarity([query_embedding], doc_embeddings)[0]

# 3. print every document with its score
for doc, score in zip(documents, scores):
    print(f"{score:.3f}  {doc}")

# 4. pick the document with the highest score
index, score = sorted(enumerate(scores), key=lambda x: x[1])[-1]

print()
print("Query:", query)
print("Most similar:", documents[index])
print(f"Similarity score: {score:.3f}")


# cosine similarity measures the angle between two vectors:
# close to 1 = very similar meaning, close to 0 = unrelated
