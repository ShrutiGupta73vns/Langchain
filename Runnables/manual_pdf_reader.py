from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ask questions about a document using LangChain's building blocks,
# but every step is still called BY HAND (no chain joins them)

model = ChatOllama(model='gemma3:1b')    # local Gemma through Ollama (open the Ollama app first)
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')   # local, already downloaded


# step 1: load the document with a loader
# (for a PDF you'd use: from langchain_community.document_loaders import PyPDFLoader)
file_path = Path(__file__).parent / 'solar_system.txt'
loader = TextLoader(file_path, encoding='utf-8')
documents = loader.load()          # a list of Document objects (text + metadata)
print(f'Loaded {len(documents)} document(s)')


# step 2: split it into chunks with a text splitter
splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30)
chunks = splitter.split_documents(documents)
print(f'Split into {len(chunks)} chunks')


# step 3: embed the chunks and store them in a FAISS vector store
# (FAISS does the embedding AND the similarity search for us)
vector_store = FAISS.from_documents(chunks, embedding)


# step 4: turn the vector store into a retriever
# a retriever takes a question and returns the most relevant chunks (k = how many)
retriever = vector_store.as_retriever(search_kwargs={'k': 2})


# step 5: take the question from the user and retrieve the relevant chunks
question = input('\nAsk a question about the document: ')
relevant_docs = retriever.invoke(question)

context = '\n\n'.join(doc.page_content for doc in relevant_docs)
print(f'\nRetrieved chunks:\n{context}')


# step 6: build the prompt with the context and the question
prompt = PromptTemplate(
    template=(
        'Context:\n{context}\n\n'
        'Answer the question using only the context above.\n'
        'Question: {question}'
    ),
    input_variables=['context', 'question'],
)
formatted_prompt = prompt.format(context=context, question=question)


# step 7: call the model and show the answer
response = model.invoke(formatted_prompt)
print('\nAnswer:', response.content)


# what the building blocks replaced (compare with the fully manual version):
#   PdfReader + our own loop        -> TextLoader
#   splitting by hand               -> RecursiveCharacterTextSplitter
#   embed_documents + cosine search -> FAISS vector store + retriever
# but we still pass every result to the next step by hand -> retrieval_qa.py does it in one chain
