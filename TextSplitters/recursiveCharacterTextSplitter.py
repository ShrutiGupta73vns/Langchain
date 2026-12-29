from langchain_text_splitters import RecursiveCharacterTextSplitter, CharacterTextSplitter

text = """CI means Continuous Integration. Every push is built and tested automatically.

CD means Continuous Delivery. Every change that passes CI is ready to release.
Continuous Deployment goes one step further and releases it automatically.

GitHub Actions runs CI/CD workflows written in YAML files."""

# RecursiveCharacterTextSplitter tries separators IN ORDER, from big to small:
#   '\n\n' (paragraphs) -> '\n' (lines) -> ' ' (words) -> '' (characters)
# It moves to a smaller separator only when a piece is still bigger than chunk_size,
# so it keeps paragraphs, lines and words whole whenever it can.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=0,
)

chunks = splitter.split_text(text)

print('RECURSIVE splitter:', len(chunks), 'chunks')
for chunk in chunks:
    print(f'[{len(chunk)} chars] {chunk!r}')   # !r shows \n, so you can see where it split


# Same text, same chunk_size, with the length-based splitter, to compare
length_splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0, separator='')

print('\nLENGTH-based splitter:')
for chunk in length_splitter.split_text(text):
    print(f'[{len(chunk)} chars] {chunk!r}')   # words cut in the middle
