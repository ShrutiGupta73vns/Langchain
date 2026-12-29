from pathlib import Path
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

splitter = CharacterTextSplitter(
    chunk_size=100,     # max characters in one chunk
    chunk_overlap=0,    # characters repeated between two chunks (try 20 and compare)
    separator=''        # '' = cut anywhere, purely by length (the default '\n\n' cuts at paragraphs)
)

# 1. Split a plain string → list of strings
text = (
    "Docker packages an app with everything it needs to run. "
    "A container runs the same way on a laptop and on a cloud server. "
    "An image is the recipe; a container is the dish made from it."
)

chunks = splitter.split_text(text)

print('Number of chunks:', len(chunks))
for chunk in chunks:
    print(f'[{len(chunk)} chars] {chunk}')   # notice: words get cut in the middle


# 2. Split Documents from a loader → list of smaller Documents
loader = PyPDFLoader(Path(__file__).parent.parent / 'DocumentLoaders' / 'docker_basics.pdf')
docs = loader.load()                     # 4 Documents (one per page)

doc_chunks = splitter.split_documents(docs)

print('\nPages:', len(docs), '-> chunks:', len(doc_chunks))
print('First chunk:', doc_chunks[0].page_content)
print('Its metadata:', doc_chunks[0].metadata['page'], '(the page number is kept)')
