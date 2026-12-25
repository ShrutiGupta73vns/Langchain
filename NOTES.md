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
