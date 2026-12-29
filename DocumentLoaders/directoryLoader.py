from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader

# DirectoryLoader loads MANY files from one folder
loader = DirectoryLoader(
    path=Path(__file__).parent / 'pdfs',   # the folder to read
    glob='*.pdf',                          # which files: every .pdf in that folder
    loader_cls=PyPDFLoader                 # which loader to use for each file
)

docs = loader.load()

# 3 PDFs x 2 pages each = 6 Documents (PyPDFLoader still makes one per page)
print('Number of documents:', len(docs))

for doc in docs:
    file_name = Path(doc.metadata['source']).name
    print(file_name, '| page', doc.metadata['page'], '|', doc.page_content.split('\n')[0])


# load() vs lazy_load()
# - load()      reads ALL files at once and returns a list -> every page sits in memory together
# - lazy_load() returns a generator -> reads ONE Document at a time, only when the loop asks for it
# Use lazy_load() when there are many or big files (e.g. 1000 PDFs), so memory doesn't fill up
print('\nload() gives:     ', type(loader.load()))        # <class 'list'>
print('lazy_load() gives:', type(loader.lazy_load()))     # <class 'generator'>

for doc in loader.lazy_load():
    print('Lazy loaded one document from', Path(doc.metadata['source']).name)   # process it, then it can be freed
