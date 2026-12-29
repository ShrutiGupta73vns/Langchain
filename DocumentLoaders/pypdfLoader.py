from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader

# Path relative to this script, so it works from any folder
loader = PyPDFLoader(Path(__file__).parent / 'docker_basics.pdf')

# PyPDFLoader makes ONE Document per page
docs = loader.load()

print('Number of documents (pages):', len(docs))

# Each Document has page_content (the text) and metadata (source, page number, ...)
print('\nFirst page text:\n', docs[0].page_content)
print('\nFirst page metadata:\n', docs[0].metadata)

# Loop over all pages
print('\nAll pages:')
for doc in docs:
    print('Page', doc.metadata['page'], '-', doc.page_content.split('\n')[0])   # first line = page title
