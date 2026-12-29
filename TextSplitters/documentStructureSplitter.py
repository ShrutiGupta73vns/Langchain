from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

# Code and Markdown have their own structure (classes, functions, headings).
# from_language() gives the recursive splitter separators that match that structure,
# so chunks end at a function or a heading instead of in the middle of one.


# 1. Python code
python_code = '''class Laptop:
    def __init__(self, brand, price):
        self.brand = brand
        self.price = price

    def discount(self, percent):
        return self.price * (100 - percent) / 100


def cheapest(laptops):
    return min(laptops, key=lambda l: l.price)
'''

python_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=150,
    chunk_overlap=0,
)

print('Python separators it tries first:', RecursiveCharacterTextSplitter.get_separators_for_language(Language.PYTHON)[:3])

print('\nPYTHON chunks:')
for chunk in python_splitter.split_text(python_code):
    print('-----')
    print(chunk)


# 2. Markdown
markdown_text = '''# Docker Notes

## Images
An image is a read-only template with the app and everything it needs.

## Containers
A container is a running copy of an image. One image can start many containers.

## Commands
Use docker build to make an image and docker run to start a container.
'''

markdown_splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.MARKDOWN,
    chunk_size=120,
    chunk_overlap=0,
)

print('\nMARKDOWN chunks:')
for chunk in markdown_splitter.split_text(markdown_text):
    print('-----')
    print(chunk)
