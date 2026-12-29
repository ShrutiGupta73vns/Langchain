import os, sys
sys.stdout.reconfigure(encoding='utf-8')          # lets the Windows terminal print characters like – and ’
os.environ['USER_AGENT'] = 'langchain-practice'   # name sent to the website; without it LangChain prints a warning

from langchain_community.document_loaders import WebBaseLoader

url = 'https://docs.python.org/3/tutorial/venv.html'

# WebBaseLoader downloads the page and uses BeautifulSoup to strip the HTML tags, keeping only the text
loader = WebBaseLoader(url)

docs = loader.load()   # → 1 Document per URL

print('Number of documents:', len(docs))
print('\nMetadata:\n', docs[0].metadata)              # source, title, description, language
print('\nText length:', len(docs[0].page_content), 'characters')

# Web pages include menus, buttons and lots of empty lines, not only the article.
# Simple cleanup: keep only the non-empty lines
lines = docs[0].page_content.splitlines()
clean_text = '\n'.join(line.strip() for line in lines if line.strip())

print('\nFirst 500 characters (cleaned):\n', clean_text[:500])

# Several pages at once: pass a list of URLs → 1 Document per URL
# loader = WebBaseLoader(['https://...page1', 'https://...page2'])
