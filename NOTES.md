# LangChain revision notes

LangChain gives every AI provider (OpenAI, Anthropic, Hugging Face, Ollama) the same interface:
create a model object, then call `.invoke()`. Switching provider = change the import and the model line.

| Folder | Model type | Input → Output |
|---|---|---|
| `LLMs/` | LLM | text → text |
| `ChatModels/` | Chat model | messages → `AIMessage` |
| `EmbeddingModels/` | Embedding model | text → list of numbers (vector) |
| `StructuredOutput/` | Chat model + schema | text → dict or object with fixed keys |
| `OutputParsers/` | Output parsers | model reply → cleaned / structured data |
| `Chains/` | Chains | several steps joined with `\|` |
| `Runnables/` | Runnables | the building blocks that chains are made of |
| `DocumentLoaders/` | Document loaders | files / PDFs → list of `Document` objects |
| `TextSplitters/` | Text splitters | long text → small chunks |
| `VectorStores/` | Vector stores | store chunk embeddings, search by meaning |

Run any file from the project root with the venv active:
`python ChatModels\messages.py`

---

## 1. LLMs — `LLMs/llm_demo.py`

```python
llm = OpenAI(model='gpt-3.5-turbo-instruct')
result = llm.invoke("what is the capital of India")
print(result)          # a plain string
```

- Older style: text in, plain string out. Today you mostly use chat models.
- `load_dotenv()` loads API keys from `.env`, so keys never go in the code.

## 2. Chat models — `ChatModels/`

```python
model = ChatOpenAI(model='gpt-4o-mini')            # chatModel_demo.py
model = ChatAnthropic(model='claude-sonnet-5-5')   # chatModel_anthropic_demo.py
result = model.invoke("what is the capital of India")
print(result.content)
```

- The result is an **AIMessage**, not a string.
  - `.content` holds the reply text.
  - `.response_metadata` holds details like token usage.

Open-source models through Hugging Face:

| | Hosted (`chatModel_hg_demo.py`) | Local (`chatModel_hg_local_demo.py`) |
|---|---|---|
| Class | `HuggingFaceEndpoint` | `HuggingFacePipeline.from_model_id` |
| Runs on | Hugging Face servers | your computer |
| Needs | `HUGGINGFACEHUB_API_TOKEN` + credits | one-time download (TinyLlama ~2.2 GB) |

Both are wrapped with `ChatHuggingFace(llm=llm)` to make a chat model.

## 3. Messages — `ChatModels/messages.py`

| Message | From | Purpose |
|---|---|---|
| `SystemMessage` | you (developer) | sets behaviour ("answer in one sentence") |
| `HumanMessage` | the user | the question |
| `AIMessage` | the model | the reply |

```python
messages = [SystemMessage(...), HumanMessage(...)]
result = model.invoke(messages)
messages.append(AIMessage(content=result.content))   # keep chat history
```

- Models don't remember earlier turns by themselves.
- A chatbot "remembers" because you send the whole message list with every call.

## 4. Structured output — `StructuredOutput/`

Get a dict or object with fixed keys back, instead of free text.

**Easy way** (`with_structured_output_typeddict.py`):

```python
class Review(TypedDict):
    summary: str
    sentiment: str

structured_model = model.with_structured_output(Review)
result = structured_model.invoke("...review...")
result['sentiment']
```

- The TypedDict defines the output's shape: the keys you want and their types.
- Only works with models that support **tool calling**: OpenAI, Anthropic, Gemini, or Ollama's `llama3.2`.
- Ollama must be running for the local version (open the Ollama app).
- Small local models need an instruction before the text ("Analyse this product review.").
- Refinements:
  - `Annotated[str, "description"]` describes a field to the model.
  - `Literal["positive", "negative", "mixed"]` limits a field to set values.

**Manual way** (`structured_output_typeddict.py`), for models without tool calling such as TinyLlama:

1. Ask for JSON in the prompt, with an example.
2. Find the `{...}` in the reply with `re` (see below).
3. Check the keys match the TypedDict.
4. Retry if they don't.

### Pydantic (`pydantic_demo.py`, `with_structured_output_pydantic.py`)

```python
class Review(BaseModel):
    key_themes: list[str] = Field(description="The main topics discussed")
    summary: str = Field(description="A brief summary of the review")
    sentiment: Literal["positive", "negative", "mixed"] = Field(description="Overall sentiment")
    pros: Optional[list[str]] = Field(default=None, description="The good points")
    name: Optional[str] = Field(default=None, description="Who wrote the review")

result = model.with_structured_output(Review).invoke("...review...")
result.summary          # dot notation: the result is a Review object
result.model_dump()     # convert to a normal dict
```

| Syntax | Meaning |
|---|---|
| `list[str]` | a list of strings |
| `Literal["a", "b"]` | only these exact values are allowed |
| `Optional[X] = Field(default=None)` | the field may be missing; it becomes `None` |
| `Field(description="...")` | tells the model what to put in the field |

- Pydantic **checks types**: wrong data raises an error. It can't check whether the *content* is right.
- `Student(**data)`: `**` unpacks a dict into keyword arguments,
  so `Student(**{'name': 'shruti'})` is the same as `Student(name='shruti')`.

### JSON Schema (`json_schema.json`, `with_structured_output_json_schema.py`)

The same schema written as a `.json` file, which any language can read.

```python
with open(Path(__file__).parent / 'json_schema.json') as f:
    review_schema = json.load(f)      # file → Python dict

result = model.with_structured_output(review_schema).invoke("...review...")
result['summary']
result.get('name')                    # .get() for optional keys that might be missing
```

| Pydantic | JSON Schema |
|---|---|
| `str` | `"type": "string"` |
| `list[str]` | `"type": "array", "items": {"type": "string"}` |
| `Literal[...]` | `"enum": [...]` |
| `Optional[str]` | `"type": ["string", "null"]`, and left out of `"required"` |
| `Field(description=...)` | `"description": "..."` |

### Which one to use

| | Schema lives in | Result | Read a field | Types checked? |
|---|---|---|---|---|
| TypedDict | Python class | `dict` | `result['summary']` | No |
| Pydantic | Python class | object | `result.summary` | Yes |
| JSON Schema | `.json` file | `dict` | `result['summary']` | No |

- **TypedDict:** you just want a dict and type hints.
- **Pydantic:** you want type checking, defaults, or objects.
- **JSON Schema:** the schema must be shared outside Python.

All three are turned into JSON Schema before being sent to the model, which is why they give the same answer.

### The `re` module (regular expressions)

`re` is a built-in Python module for finding text that matches a pattern.

```python
match = re.search(r'\{.*?\}', text, re.DOTALL)
```

| Part | Meaning |
|---|---|
| `r'...'` | raw string, so backslashes are kept as typed |
| `\{` and `\}` | a literal `{` and `}` (the backslash means "the actual character") |
| `.` | any character |
| `*` | repeated any number of times |
| `?` | stop at the first `}` found, not the last |
| `re.DOTALL` | let `.` also match newlines, for JSON split over several lines |
| `match.group()` | the text that matched |

Example: `'Response: {"summary": "Good", "sentiment": "positive"}'` → the match is the
`{...}` part, which `json.loads()` turns into a dict.

## 5. Embeddings — `EmbeddingModels/`

- Text → vector (list of numbers).
- Texts with similar meanings get vectors that are close together.

```python
embedding.embed_query("one text")          # one vector, for a question
embedding.embed_documents([t1, t2, t3])    # one vector per text, for documents
```

| | `embedding_openai_demo.py` | `embedding_hf_local_demo.py` |
|---|---|---|
| Class | `OpenAIEmbeddings` | `HuggingFaceEmbeddings` |
| Model | `text-embedding-3-small` | `all-MiniLM-L6-v2` (local, free) |
| Vector size | you choose (`dimensions=32`) | always 384 |

## 6. Document similarity — `EmbeddingModels/document_similarity.py`

The core idea behind semantic search and RAG.

```python
from sklearn.metrics.pairwise import cosine_similarity

doc_embeddings = embedding.embed_documents(documents)
query_embedding = embedding.embed_query(query)
scores = cosine_similarity([query_embedding], doc_embeddings)[0]
index, score = sorted(enumerate(scores), key=lambda x: x[1])[-1]
```

- `sklearn.metrics.pairwise` is the part of scikit-learn that compares lists of vectors pair by pair.
- **Cosine similarity:** near 1 means similar meaning; near 0 means unrelated.
- **Why the brackets:**
  - `[query_embedding]` is in brackets because the function expects a list of vectors.
  - `[0]` takes out the single row of scores.
- **The `sorted` line:**
  - `enumerate` makes `(index, score)` pairs.
  - `key=lambda x: x[1]` sorts the pairs by score.
  - `[-1]` takes the highest.

---

## 7. Output parsers — `OutputParsers/`

- **Use them when:** the model can't do `with_structured_output` (no tool calling). In practice I use TinyLlama for these demos.
- **What they do:** turn the model's reply into something usable.

### StrOutputParser (`str_output_parser.py`)

```python
parser = StrOutputParser()
parser.invoke(result)                   # AIMessage → plain string (same as result.content)

chain = template | model | parser       # | (pipe) passes each step's output into the next
chain.invoke({'topic': 'black holes'})  # returns a string directly
```

- **Its real use is in chains.** It turns one step's `AIMessage` into text, so the text can fill the next prompt:
  `template1 | model | parser | template2 | model | parser`
- **`PromptTemplate`** is a prompt with blanks like `{topic}`, which you fill in with `invoke({'topic': ...})`.
- **Small models and instructions:** they follow an instruction better when it comes *after* a long text, not before it.

### JsonOutputParser (`json_output_parser.py`)

Model used: `gemma3:1b` through Ollama (`ollama pull gemma3:1b`).
TinyLlama was too unreliable here: it often wrote Python code instead of JSON.

```python
parser = JsonOutputParser()
parser.get_format_instructions()        # "Return a JSON object."

template = PromptTemplate(
    template='Give me the name, age and city of a fictional person.\n\n{format_instruction}',
    input_variables=[],
    partial_variables={'format_instruction': parser.get_format_instructions()},
)

chain = template | model | parser
chain.invoke({})                        # → {'name': ..., 'age': ..., 'city': ...}
```

- **What it does:** turns the model's text reply into a Python dict.
- **`partial_variables`** fills a blank once, when the template is created, so `invoke` only needs the normal inputs.
- **It also handles replies wrapped in ```` ```json ```` fences**, which models often add.
- **Limitation: no schema.** The model decides the keys. For fixed keys, use `StructuredOutputParser` or `PydanticOutputParser`.

### StructuredOutputParser (`structured_output_parser.py`)

```python
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema
# LangChain 1.x moved it here; old tutorials use `from langchain.output_parsers import ...`

schema = [
    ResponseSchema(name='country', description='The country the city is in'),
    ResponseSchema(name='famous_food', description='One food the city is famous for'),
]
parser = StructuredOutputParser.from_response_schemas(schema)

template = PromptTemplate(
    template='Tell me about the city of {city}.\n\n{format_instruction}',
    input_variables=['city'],
    partial_variables={'format_instruction': parser.get_format_instructions()},
)
chain = template | model | parser
chain.invoke({'city': 'Jaipur'})        # → {'country': 'India', 'famous_food': '...'}
```

- **You choose the keys** with `ResponseSchema(name=..., description=...)`.
- **The format instructions are generated from the schema:** the parser asks for a ```` ```json ```` block listing each key and its description.
- **Limitation: no type checking.** Every value is just text, and nothing checks it. `PydanticOutputParser` fixes that.
- **Mixing blanks:** `input_variables` are filled at `invoke` time; `partial_variables` are filled once, up front.

### PydanticOutputParser (`pydantic_output_parser.py`)

```python
from langchain_core.output_parsers import PydanticOutputParser

class Movie(BaseModel):
    title: str = Field(description='The name of the movie')
    release_year: int = Field(gt=1900, lt=2030, description='The year the movie came out')
    rating: float = Field(ge=0, le=10, description='Rating out of 10')
    genres: list[str] = Field(description='The genres of the movie')

parser = PydanticOutputParser(pydantic_object=Movie)
chain = template | model | parser
result = chain.invoke({'genre': 'science fiction'})
result.title                 # a Movie object: dot notation, real int/float values
```

- **You choose the keys and their types, and the values are checked.**
  - `"1982"` (text) is converted to `1982` (int) automatically.
  - A rating of 15 breaks `le=10`, so you get an error instead of bad data.
- **Field rules:**
  - `gt` / `lt` mean greater / less than.
  - `ge` / `le` mean greater-or-equal / less-or-equal.
- **Gotcha with small models:** the format instructions contain a full JSON Schema, and Gemma copied the schema back
  (`{'properties': ...}`) instead of filling it in. The fix was to add an example of a filled-in answer at the end of the prompt.
- **Literal braces in a PromptTemplate:** write `{{` and `}}`. A single `{...}` is treated as a blank to fill.

| Parser | Who picks the keys | Types checked? |
|---|---|---|
| `StrOutputParser` | no keys (plain text) | — |
| `JsonOutputParser` | the model | No |
| `StructuredOutputParser` | you | No |
| `PydanticOutputParser` | you | Yes |

## 8. Chains — `Chains/`

### Simple chain (`simple_chain.py`)

```python
chain = prompt | model | parser
chain.invoke({'topic': 'octopuses'})    # → a string

chain.get_graph().print_ascii()         # draws the chain in the terminal (needs grandalf)
```

- `|` (pipe) joins steps. Each step's output becomes the next step's input:
  - `prompt` fills `{topic}` and gives a prompt.
  - `model` reads the prompt and gives an `AIMessage`.
  - `parser` pulls out the text and gives a string.
- Without a chain, the same thing takes three calls: `prompt.invoke(...)`, then `model.invoke(...)`, then `parser.invoke(...)`.

### Sequential chain (`sequential_chain.py`)

Steps run one after another; the output of step 1 becomes the input of step 2.

```python
prompt1 = PromptTemplate(template='Explain {topic} to a beginner in one short paragraph.', ...)
prompt2 = PromptTemplate(template='Here is an explanation:\n\n{text}\n\nWrite 3 short quiz questions...', ...)

chain = prompt1 | model | parser | prompt2 | model | parser
chain.invoke({'topic': 'photosynthesis'})   # → the quiz
```

- **The parser in the middle is required.** It turns step 1's `AIMessage` into a string that can fill `prompt2`.
- **How the string reaches `{text}`:** `prompt2` has only one blank, so LangChain puts the incoming string into it automatically.
  With two or more blanks, you'd need to pass a dict.

### Parallel chain (`parallel_chain.py`)

Several branches get the same input and run at the same time; their results are then merged.

```python
from langchain_core.runnables import RunnableParallel

parallel_chain = RunnableParallel({
    'pros': prompt_pros | model1 | parser,     # gemma3:1b
    'cons': prompt_cons | model2 | parser,     # llama3.2
})
# parallel_chain.invoke({'topic': ...}) → {'pros': '...', 'cons': '...'}

merge_chain = prompt_verdict | model1 | parser  # prompt uses {pros} and {cons}
chain = parallel_chain | merge_chain
```

- **Same input for every branch:** each branch receives the same `{'topic': ...}`.
- **The output is a dict with one key per branch**, and those keys fill the blanks of the next prompt (`{pros}`, `{cons}`).
  This is how you pass a prompt with several blanks.
- **Each branch can use a different model.**
- **On a laptop, Ollama may still queue the calls.** LangChain sends them at the same time, but a local Ollama often
  answers one at a time. With hosted APIs (OpenAI etc.) they really do run together.

### Conditional chain (`conditional_chain.py`)

Picks one branch based on the input. Example: route a customer message to a complaint, question or praise reply.

```python
from langchain_core.runnables import RunnableBranch, RunnableLambda, RunnablePassthrough

branch_chain = RunnableBranch(
    (lambda x: x['type'].type == 'complaint', complaint_chain),
    (lambda x: x['type'].type == 'question', question_chain),
    (lambda x: x['type'].type == 'praise', praise_chain),
    RunnableLambda(lambda x: "Sorry, we couldn't understand your message."),   # default
)

chain = RunnablePassthrough.assign(type=classifier_chain) | branch_chain
```

- **`RunnableBranch`** takes `(condition, chain)` pairs, checked in order; the first True one runs.
  The last item has no condition: it's the default, used when nothing matched.
- **`RunnableLambda`** turns a normal Python function into a chain step.
- **`RunnablePassthrough.assign(key=chain)`** keeps the input and adds a new key:
  `{'message': ...}` → `{'message': ..., 'type': MessageType(...)}`.
  It's needed because the reply chains want the original message, not just the type.
- **The classifier must be reliable, or the wrong branch runs.** What I tried:
  - gemma3:1b + `PydanticOutputParser` sometimes replied just `question` (not JSON) and crashed.
  - llama3.2 + `with_structured_output` (tool calling) worked on its own, but sent every message to `complaint` in the full run.
  - **What worked:** gemma3:1b + `with_structured_output(MessageType, method='json_schema')`, with `temperature=0`.
- **`method='json_schema'` uses Ollama's JSON mode:** Ollama forces the reply to match the schema, so it's always valid JSON.
  It works even for models without tool calling, like Gemma.
- **Describe each category in the classification prompt** (e.g. "complaint: the customer is unhappy about something").
  It made llama3.2's JSON mode go from 3/6 to 6/6 correct.
- **Two different local models are slow:** Ollama swaps them in and out of memory, so each switch costs time.
  Use one model when you can.

## 9. Runnables — `Runnables/`

Why runnables exist: first see how much manual work there is without them.

### Manual flow (`manual_flow.py`)

```python
topic = input('Enter a topic: ')                 # 1. take input
formatted_prompt = prompt.format(topic=topic)    # 2. fill the prompt
response = model.invoke(formatted_prompt)        # 3. call the model
print(response.content)                          # 4. pull out the text
```

Every step is written out separately, and each result is passed to the next by hand.

### LLMChain (`llm_chain_flow.py`), the old way

```python
from langchain_classic.chains import LLMChain   # old; now lives in langchain_classic

chain = LLMChain(llm=model, prompt=prompt)
result = chain.invoke({'topic': topic})          # → {'topic': '...', 'text': '...'}
result['text']
```

- One call replaces the manual steps.
- Today you'd write `prompt | model | parser` instead. Runnables replaced LLMChain.

### Document reader with building blocks, steps called by hand (`manual_pdf_reader.py`)

Reads `solar_system.txt`.

```python
documents = TextLoader(file_path, encoding='utf-8').load()                  # 1. load → list of Documents
chunks = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=30) \
             .split_documents(documents)                                     # 2. split
vector_store = FAISS.from_documents(chunks, embedding)                       # 3. embed + store
retriever = vector_store.as_retriever(search_kwargs={'k': 2})                # 4. retriever
relevant_docs = retriever.invoke(question)                                   # 5. find relevant chunks
context = '\n\n'.join(doc.page_content for doc in relevant_docs)
formatted_prompt = prompt.format(context=context, question=question)         # 6. build prompt
response = model.invoke(formatted_prompt)                                    # 7. ask the model
```

- **Loader:** reads a file into `Document` objects, each holding `page_content` (the text) and `metadata`.
  For PDFs, use `PyPDFLoader` instead of `TextLoader`.
- **Text splitter:** cuts the text into chunks of about `chunk_size` characters.
  `chunk_overlap` repeats a little text between neighbouring chunks, so a sentence cut in half isn't lost.
- **FAISS:** a vector store. It embeds the chunks and finds the most similar ones for us,
  replacing our own `embed_documents` + `cosine_similarity` code.
- **Retriever:** question in → most relevant chunks out. `k` sets how many chunks it returns.
- This is the basic idea of **RAG** (Retrieval-Augmented Generation): find the relevant part of a document,
  then give only that part to the model.
- **Still manual:** we pass each step's result to the next by hand.

### RetrievalQA (`retrieval_qa.py`), the old ready-made RAG chain

```python
from langchain_classic.chains import RetrievalQA

qa_chain = RetrievalQA.from_chain_type(llm=model, retriever=retriever)
result = qa_chain.invoke({'query': question})    # → {'query': '...', 'result': '...'}
result['result']
```

- One call does steps 5–7: retrieve the chunks → put them in a prompt with the question → call the model.
- **The input key must be `'query'`** and the answer is in `result['result']`.
- Like `LLMChain`, it's the old way. Runnables replaced it.

Warning you'll see: `langchain-community is being sunset`. It's harmless for now; LangChain is moving these
classes into separate packages over time.

### RunnableSequence (`runnableSequence.py`)

```python
from langchain_core.runnables import RunnableSequence   # NOT langchain.schema.runnable (removed in 1.x)

chain = RunnableSequence(prompt, model, parser)   # same as prompt | model | parser
```

- Runs steps one after another; each step's output is the next step's input.

### RunnableParallel (`runnableParallel.py`)

```python
parallel_chain = RunnableParallel({
    'dish': RunnableSequence(prompt_dish, model, parser),
    'tip':  RunnableSequence(prompt_tip, model, parser),
})
parallel_chain.invoke({'country': 'Japan'})   # → {'dish': '...', 'tip': '...'}
```

- Every branch gets the **same input**. The output is a dict whose keys are the names you gave.
- `UnicodeEncodeError: 'charmap'` means the model added an emoji and the Windows terminal couldn't print it.
  Fix: `sys.stdout.reconfigure(encoding='utf-8')` at the top.

### RunnablePassthrough (`runnablePassthrough.py`)

```python
parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),                                 # returns its input unchanged
    'explanation': RunnableSequence(prompt_explain, model, parser),
})
final_chain = RunnableSequence(joke_chain, parallel_chain)   # → {'joke': '...', 'explanation': '...'}
```

- Use it to **keep an earlier output** while other branches transform it.
- Without it you'd get only the explanation and lose the joke.
- A prompt with a single variable (`{text}`) accepts a plain string, so the joke string goes straight in.

### RunnableLambda (`runnableLambda.py`)

```python
def word_count(text):
    return len(text.split())

parallel_chain = RunnableParallel({
    'joke': RunnablePassthrough(),
    'word_count': RunnableLambda(word_count),   # any Python function becomes a chain step
})
final_chain = RunnableSequence(joke_chain, parallel_chain)   # → {'joke': '...', 'word_count': 16}
```

- Use it to add **your own Python logic** (cleaning, counting, formatting) in the middle of a chain.
- The function gets one input (the previous step's output) and returns one value.

### RunnableBranch (`runnableBranch.py`)

```python
branch_chain = RunnableBranch(
    (lambda text: len(text.split()) > 50, RunnableSequence(prompt_bullets, model, parser)),  # if
    RunnablePassthrough(),                                                                     # else
)
final_chain = RunnableSequence(explain_chain, branch_chain)
```

- It works like **if / elif / else**: `(condition, chain)` pairs are checked in order and the first True one runs.
- The last item has no condition. It's the default, and it's required.
- Only ONE branch runs (RunnableParallel runs ALL of them).

---

## 10. Document loaders — `DocumentLoaders/`

A loader reads a source (a file, PDF or web page) and returns a **list of `Document` objects**.
Each has `page_content` (the text) and `metadata` (where it came from).

### TextLoader (`textLoader.py`, `mcp.txt`)

```python
loader = TextLoader('DocumentLoaders/mcp.txt', encoding='utf-8')
docs = loader.load()    # → 1 Document for the whole file
```

- `encoding='utf-8'`: Windows reads files as `cp1252` by default, which fails on characters like `–` and `"`.
- A relative path like `'mcp.txt'` is looked up from the folder you **run** from, not where the script is.
  To make it work from anywhere, use `Path(__file__).parent / 'mcp.txt'`.

### PyPDFLoader (`pypdfLoader.py`, `docker_basics.pdf`)

```python
loader = PyPDFLoader(Path(__file__).parent / 'docker_basics.pdf')
docs = loader.load()    # → 1 Document PER PAGE (4 pages → 4 Documents)
docs[0].metadata        # {'source': '...docker_basics.pdf', 'total_pages': 4, 'page': 0, 'page_label': '1', ...}
```

- `page` starts at 0. `page_label` is the number printed on the page.
- It works only on PDFs that contain text. Scanned image PDFs need OCR, which is a different loader.

### DirectoryLoader (`directoryLoader.py`, `pdfs/` folder)

```python
loader = DirectoryLoader(
    path=Path(__file__).parent / 'pdfs',   # folder
    glob='*.pdf',                          # which files ('**/*.pdf' also searches subfolders)
    loader_cls=PyPDFLoader                 # loader used for EACH file
)
docs = loader.load()    # 3 PDFs × 2 pages → 6 Documents
```

- It doesn't read files itself. It finds them, then runs `loader_cls` on each one.
- `metadata['source']` tells you which file each Document came from.

**`load()` vs `lazy_load()`**

| | `load()` | `lazy_load()` |
|---|---|---|
| Returns | a `list`, with everything loaded right away | a `generator`, which loads one Document at a time inside the loop |
| Memory | all pages in memory together | only the current page |
| Use when | few or small files | many or big files (for example, 1000 PDFs) |

### WebBaseLoader (`webBaseLoader.py`)

```python
os.environ['USER_AGENT'] = 'langchain-practice'   # set BEFORE the import, or you get a warning
loader = WebBaseLoader('https://docs.python.org/3/tutorial/venv.html')   # or a list of URLs
docs = loader.load()   # → 1 Document per URL; metadata has source, title, description, language
```

- It downloads the page with `requests` and removes the HTML tags with BeautifulSoup (`bs4`).
- It keeps **all** the text, including menus and empty lines, so clean it before using it.
- It works for static pages only. Pages built by JavaScript come back almost empty.

### CSVLoader (`csvLoader.py`, `laptops.csv`)

```python
loader = CSVLoader(file_path=Path(__file__).parent / 'laptops.csv', encoding='utf-8')
docs = loader.load()    # → 1 Document per ROW (5 rows → 5 Documents; the header isn't one)
docs[0].page_content    # 'brand: Lenovo\nmodel: IdeaPad Slim 3\nram_gb: 16\n...'
docs[0].metadata        # {'source': '...laptops.csv', 'row': 0}
```

- Each row becomes `column: value` lines, so the model sees what each number means.

### Which loader gives how many Documents

| Loader | One Document per |
|---|---|
| TextLoader | file |
| PyPDFLoader | page |
| DirectoryLoader | whatever `loader_cls` gives, for every file |
| WebBaseLoader | URL |
| CSVLoader | row |

---

## 11. Text splitters — `TextSplitters/`

Why split: models and embeddings have a size limit, and small chunks make search more precise.

### CharacterTextSplitter: length-based (`characterTextSplitter.py`)

```python
from langchain_text_splitters import CharacterTextSplitter

splitter = CharacterTextSplitter(chunk_size=100, chunk_overlap=0, separator='')
splitter.split_text(text)          # string      → list of strings
splitter.split_documents(docs)     # Documents   → list of smaller Documents (metadata like page is kept)
```

- `chunk_size`: the maximum number of characters per chunk.
- `chunk_overlap`: characters repeated at the start of the next chunk, so meaning isn't lost at the cut.
- `separator=''` cuts purely by length. The default `'\n\n'` cuts only at paragraph breaks.
- Downside: it **cuts words and sentences in half** (`"a laptop an" | "d on a cloud server"`).
  RecursiveCharacterTextSplitter fixes that.
- **Why overlap:** so an idea that falls on a cut still appears whole in at least one chunk. A common amount is 10–20% of `chunk_size`.

### RecursiveCharacterTextSplitter: text-structure based (`recursiveCharacterTextSplitter.py`)

```python
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0)
splitter.split_text(text)
```

- It tries separators **in order**: `'\n\n'` (paragraph) → `'\n'` (line) → `' '` (word) → `''` (character).
- It goes to a smaller separator only if a piece is still bigger than `chunk_size`.
- Result: chunks end at paragraph, line or word boundaries, and words are never cut.
  On the same text, the length-based splitter produced `"goes one step furth" | "er and releases"`.
- It's the **default choice** for most RAG apps.

### Document-structure based (`documentStructureSplitter.py`)

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,     # or Language.MARKDOWN, JS, JAVA, HTML, ...
    chunk_size=150, chunk_overlap=0,
)
```

- It's the same recursive splitter with **separators for that language**.
  For Python they start with `'\nclass '`, `'\ndef '`, `'\n\tdef '`. For Markdown they're the headings `#`, `##`, ...
- Chunks end at a class, a function or a heading, so each chunk is one complete piece.
- See the separators with `RecursiveCharacterTextSplitter.get_separators_for_language(Language.PYTHON)`.

### SemanticChunker: meaning based (`semanticSplitter.py`)

```python
from langchain_experimental.text_splitter import SemanticChunker   # pip install langchain-experimental

splitter = SemanticChunker(
    embeddings,                              # HuggingFaceEmbeddings all-MiniLM-L6-v2 (local)
    buffer_size=0,
    breakpoint_threshold_type='percentile',  # also: 'standard_deviation', 'interquartile', 'gradient'
    breakpoint_threshold_amount=80,
)
```

- How it works: split into sentences → embed each one → measure the distance between neighbours → **cut where the meaning jumps**.
- It needs no `chunk_size`. Chunk size depends on the topics.
- **Needs tuning**: with the defaults, my 3-topic text came out as 2 chunks cut in the wrong places.
  Lower `breakpoint_threshold_amount` gives more cuts.
  `buffer_size` (default 1) compares each sentence together with its neighbours, which made the cuts land a sentence late.
- It's slower (one embedding per sentence) and still `experimental`. Use it when topics change without clear paragraph breaks.

### Which splitter to use

| Splitter | Splits by | Use when |
|---|---|---|
| CharacterTextSplitter | character count | rarely; quick tests |
| RecursiveCharacterTextSplitter | paragraph → line → word | **default for normal text** |
| `.from_language(...)` | code / Markdown structure | code, Markdown, HTML |
| SemanticChunker | change in meaning | mixed topics with no clear structure |

---

## 12. Vector stores — `VectorStores/`

A **vector store** is a database that stores embeddings together with the original text and metadata,
and lets you **search by meaning**: your question is embedded, and the closest chunks come back.

### Chroma (`chroma_demo.py`)

```python
from langchain_chroma import Chroma            # pip install langchain-chroma

vector_store = Chroma(
    collection_name='backend_tools',           # like a table
    embedding_function=embeddings,             # embeds the texts AND the questions
    persist_directory='.../chroma_db',         # saved to disk (git-ignored)
)
vector_store.add_documents(documents=docs, ids=ids)       # same ids again = overwrite, no duplicates
vector_store.get(include=['documents', 'metadatas'])      # look inside
vector_store.similarity_search(question, k=2)             # top 2 by meaning
vector_store.similarity_search_with_score(question, k=2)  # + DISTANCE (lower = more similar)
vector_store.similarity_search(q, k=2, filter={'category': 'devops'})   # + metadata filter
vector_store.update_document(document_id='doc5', document=new_doc)
vector_store.delete(ids=['doc4'])
```

- "Where can I keep my files online?" found the S3 doc, even though it never says "keep" or "online". That's search by meaning.
- Chroma's score is a **distance**, so lower is better. `cosine_similarity` was the opposite: higher was better.
- Without `persist_directory`, everything is kept in memory only and is gone when the script ends.

---

## Errors I hit and what they meant

| Error | Cause |
|---|---|
| `can't open file` | ran from the wrong folder; use `python ChatModels\file.py` from the project root |
| `No module named ...` | venv not active, so global Python ran |
| `'llm' is not recognized` | pasted Python into the terminal; put code in a `.py` file and run the file |
| HF `401` | wrong token; the variable must be `HUGGINGFACEHUB_API_TOKEN` |
| HF `model_not_supported` | that model isn't hosted (TinyLlama isn't; `Llama-3.1-8B-Instruct` is) |
| HF `402` | token missing the inference permission, or no credits |

## Self-test

1. What's the difference between the output of `llm.invoke()` and `model.invoke()`?
2. Why do you append the `AIMessage` to the `messages` list?
3. Why does `with_structured_output` work with `llama3.2` but not TinyLlama?
4. When do you use `embed_query` and when `embed_documents`?
5. Cosine similarity 0.62 vs 0.06: which document matches better?
