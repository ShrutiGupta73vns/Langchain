from pathlib import Path
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Local embedding model (384 numbers per text)
embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

# 1. Create the vector store. It is saved to disk in the chroma_db folder,
#    so the data is still there the next time you run the file
vector_store = Chroma(
    collection_name='backend_tools',                              # like a table name
    embedding_function=embeddings,                                # used to embed texts AND questions
    persist_directory=str(Path(__file__).parent / 'chroma_db'),   # where to save it
)

# 2. Some Documents: text + metadata
docs = [
    Document(page_content='Docker packages an app and everything it needs into a container that runs the same everywhere.',
             metadata={'category': 'devops'}),
    Document(page_content='GitHub Actions runs tests automatically every time code is pushed to the repository.',
             metadata={'category': 'devops'}),
    Document(page_content='Amazon S3 stores files, called objects, inside buckets in the cloud.',
             metadata={'category': 'cloud'}),
    Document(page_content='AWS EC2 gives you virtual servers that you can rent by the hour.',
             metadata={'category': 'cloud'}),
    Document(page_content='FastAPI is a Python framework for building web APIs, with automatic data checks.',
             metadata={'category': 'backend'}),
]
ids = ['doc1', 'doc2', 'doc3', 'doc4', 'doc5']

# 3. Add them: each text is embedded and stored with its id and metadata
#    (same ids again = overwrite, so running the file twice does not create duplicates)
vector_store.add_documents(documents=docs, ids=ids)

# 4. Look inside: what is stored
stored = vector_store.get(include=['documents', 'metadatas'])   # add 'embeddings' to see the numbers
print('Stored documents:', len(stored['ids']))

# 5. Search by MEANING: the question is embedded and compared with every stored embedding
question = 'Where can I keep my files online?'
results = vector_store.similarity_search(question, k=2)

print('\nQuestion:', question)
for doc in results:
    print('-', doc.page_content, doc.metadata)

# 6. Search with scores (Chroma returns DISTANCE: lower = more similar)
print('\nWith scores:')
for doc, score in vector_store.similarity_search_with_score(question, k=2):
    print(f'- {score:.3f} | {doc.page_content}')

# 7. Search + metadata filter: only look inside one category
print('\nOnly devops docs:')
for doc in vector_store.similarity_search('automate my tests', k=2, filter={'category': 'devops'}):
    print('-', doc.page_content)

# 8. Update a document (same id, new text)
vector_store.update_document(
    document_id='doc5',
    document=Document(page_content='FastAPI builds fast Python APIs and creates interactive docs at /docs.',
                      metadata={'category': 'backend'}),
)
print('\nAfter update:', vector_store.get(ids=['doc5'])['documents'])

# 9. Delete a document by id
vector_store.delete(ids=['doc4'])
print('After delete, stored documents:', len(vector_store.get()['ids']))
