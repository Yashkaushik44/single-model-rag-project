
# Local RAG Question Answering

A minimal, fully local Retrieval-Augmented Generation (RAG) system. It indexes your Markdown files, retrieves the most relevant chunks for a question using cosine similarity, and answers using a local LLM served by [Ollama](https://ollama.com). Nothing leaves your machine.

Use it from a console menu or as a REST API built with FastAPI.

## Features

- Fully local: embeddings and chat run through Ollama
- Reads every `.md` file in the `docs/` folder
- Paragraph-based chunking (split on blank lines)
- Semantic search with cosine similarity implemented in NumPy
- Answers strictly from retrieved context, otherwise replies `I don't Know`
- Two interfaces: interactive console menu and FastAPI endpoint (`POST /query`)
- Swagger UI available at `/docs` when the API server is running

## How It Works

```
docs/*.md ──► split into paragraphs ──► embed (nomic-embed-text) ──► chunk vectors
                                                                          │
question ──► embed ──► cosine similarity vs. chunks ──► top-k chunks ◄────┘
                                                            │
                                  prompt (context + question) ──► qwen3:4b-instruct ──► answer
```

1. **Chunking:** each Markdown file in `docs/` is split on blank lines into paragraph chunks.
2. **Embedding:** all chunks are embedded once at startup through Ollama's `/api/embed`.
3. **Retrieval:** the question is embedded, scored against every chunk with cosine similarity, and the top `k` (default 5) chunks are returned.
4. **Generation:** the chunks are placed in a prompt that instructs the model to answer using only that context.

### Cosine similarity

```
score = (chunk_vectors @ question_vector) / (||chunk_vectors|| * ||question_vector||)
```

The dot product measures how closely two vectors point in the same direction. Dividing by the magnitudes normalizes the score to the range -1 to 1, so longer vectors are not unfairly favored.

## Requirements

- **Python 3.15+** (the project uses `lazy import` syntax, introduced by PEP 810)
- [Ollama](https://ollama.com) installed and running on `http://localhost:11434`
- Python packages: `requests`, `numpy`, `fastapi`, `pydantic`, `uvicorn`

## Installation

```bash
# 1. Clone the repository
git clone <your-repo-url>
cd <your-repo-folder>

# 2. Install dependencies
pip install requests numpy fastapi pydantic uvicorn

# 3. Pull the required Ollama models
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

## Project Structure

```
.
├── main.py       # Indexing, retrieval, LLM calls, API and console menu
├── docs/         # Your Markdown knowledge base (*.md files)
├── LICENSE
└── README.md
```

## Usage

1. Add your Markdown files to the `docs/` folder.
2. Make sure Ollama is running.
3. Start the app:

```bash
python main.py
```

On startup it indexes the documents and prints `indexed N chunks`, then shows the menu:

```
0.Exit
1.Ask question
2.Start API Server
```

### Option 1: Ask a question (console)

Choose `1`, type your question, and the answer is printed in the terminal.

### Option 2: Start the API server

Choose `2` to start the server on `http://localhost:8000`.

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "your question"}'
```

Response:

```json
{
  "answer": "..."
}
```

Interactive API docs: `http://localhost:8000/docs`

## Configuration

Edit the constants at the top of `main.py`:

| Variable      | Default                  | Description                  |
|---------------|--------------------------|------------------------------|
| `OLLAMA`      | `http://localhost:11434` | Ollama server URL            |
| `EMBED_MODEL` | `nomic-embed-text`       | Model used for embeddings    |
| `CHAT_MODEL`  | `qwen3:4b-instruct`      | Model used to generate answers |

The number of retrieved chunks is controlled by the `k` parameter of `retrieve()` (default `5`).

## Limitations

- Chunks are in-memory only; documents are re-embedded on every start
- Chunking is paragraph-based, so very long paragraphs become single large chunks
- Only `.md` files directly inside `docs/` are indexed
- Answer quality depends on the local models used

## Possible Improvements

- Persist embeddings to disk or a vector database
- Overlapping or size-based chunking
- Support for more file types (PDF, TXT)
- Streaming responses
- Source citations in answers

## License

MIT License
 
Copyright (c) 2026 Yash Kaushik
 
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
 
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
 
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
