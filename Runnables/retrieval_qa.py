from pathlib import Path

# RetrievalQA is an OLD ready-made chain (now in langchain_classic), like LLMChain
from langchain_classic.chains import RetrievalQA
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

model = ChatOllama(model='gemma3:1b')    # local Gemma through Ollama (open the Ollama app first)
embedding = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')   # local, already downloaded


# setup: same as manual_pdf_reader.py (load -> split -> FAISS -> retriever)
file_path = Path(__file__).parent / 'solar_system.txt'
documents = TextLoader(file_path, encoding='utf-8').load()
chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30).split_documents(documents)
vector_store = FAISS.from_documents(chunks, embedding)
retriever = vector_store.as_retriever(search_kwargs={'k': 2})


# RetrievalQA joins the retriever and the model into one chain.
# it does steps 5-7 of the manual version for us:
#   retrieve the chunks -> put them in a prompt with the question -> call the model
qa_chain = RetrievalQA.from_chain_type(llm=model, retriever=retriever)

question = input('Ask a question about the document: ')

result = qa_chain.invoke({'query': question})   # RetrievalQA expects the key 'query'

print(result)                      # a dict: {'query': '...', 'result': '...'}
print('\nAnswer:', result['result'])


# compare with manual_pdf_reader.py:
#   manual:      retriever.invoke -> join chunks -> prompt.format -> model.invoke -> .content
#   RetrievalQA: qa_chain.invoke({'query': question})
