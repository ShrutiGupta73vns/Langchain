from langchain_huggingface import HuggingFaceEmbeddings
from langchain_experimental.text_splitter import SemanticChunker

# Local embedding model (the same one used in EmbeddingModels/)
embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

# How SemanticChunker works:
# 1. splits the text into sentences
# 2. makes an embedding for each sentence
# 3. compares each sentence with the next one
# 4. cuts where the meaning changes a lot (a big jump in distance)
splitter = SemanticChunker(
    embeddings,
    buffer_size=0,                           # compare single sentences (default 1 also mixes in the neighbours,
                                             # which made the cuts land one sentence late in this short text)
    breakpoint_threshold_type='percentile',  # cut at the biggest jumps in distance...
    breakpoint_threshold_amount=80,          # ...the top 20% of them. Lower = more cuts, higher = fewer
)

# 3 topics written as ONE paragraph: no '\n' to help the other splitters
text = (
    "Virat Kohli scored a century in the final. The crowd cheered as he raised his bat. "
    "India won the match by six wickets. "
    "Paneer butter masala is cooked in a tomato and cream gravy. Add butter and spices at the end for flavour. "
    "Serve it hot with naan or rice. "
    "Jupiter is the largest planet in the Solar System. It has a giant storm called the Great Red Spot. "
    "Jupiter has more than ninety moons."
)

chunks = splitter.split_text(text)

print('Number of chunks:', len(chunks))
for i, chunk in enumerate(chunks, start=1):
    print(f'\nChunk {i}:\n{chunk}')
