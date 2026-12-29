from pathlib import Path
from langchain_community.document_loaders import CSVLoader

loader = CSVLoader(file_path=Path(__file__).parent / 'laptops.csv', encoding='utf-8')

# CSVLoader makes ONE Document per ROW (the header row is not a Document)
docs = loader.load()

print('Number of documents (rows):', len(docs))

# page_content is the row written as "column: value" lines
print('\nFirst row text:\n', docs[0].page_content)

# metadata has the file name and the row number (starts at 0)
print('\nFirst row metadata:\n', docs[0].metadata)
