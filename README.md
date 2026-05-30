# Telecom Support Chat

A Retrieval-Augmented Generation (RAG) customer care chatbot for telecom support. It answers questions about mobile connectivity, billing, SIM issues, roaming, and account problems by retrieving relevant context from FAQs, resolved tickets, and a telecom guide.

## Features

- Streamlit web chat and CLI chat.
- Optional conversation memory, default ON.
- Source citations in answers, using FAQ IDs, ticket IDs, or guide page/chunk labels.
- Confidence fallback: if retrieval does not find a strong enough match, the app skips the LLM and tells the customer to call 611.
- Retrieval evaluation script for ticket top-3 recall.

## Architecture

```text
User question
     |
     v
Scored Chroma retrieval
  |-- faq      top 3 from data/faq.csv
  |-- tickets  top 3 from data/tickets.db
  |-- guides   top 3 from data/telecom_guide.pdf
     |
     v
Threshold filter (score <= 1.2)
     |
     |-- no confident chunks -> canned 611 fallback
     |
     v
Prompt with optional memory + cited context
     |
     v
Qwen3-32B on Groq -> Answer with citations
```

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`  
**LLM:** `qwen/qwen3-32b` served by Groq

## Project Structure

```text
11_project_telecom_chatbot/
|-- app.py              # Streamlit web UI
|-- main.py             # CLI entry point
|-- rag_chain.py        # RAG chain, memory, citations, fallback
|-- retriever.py        # Scored Chroma retrieval helpers
|-- eval_retrieval.py   # Ticket top-3 recall evaluator
|-- ingest_faq.py       # Loads data/faq.csv into Chroma collection 'faq'
|-- ingest_tickets.py   # Loads data/tickets.db into Chroma collection 'tickets'
|-- ingest_pdf.py       # Loads data/telecom_guide.pdf into Chroma collection 'guides'
|-- data/
|   |-- faq.csv
|   |-- tickets.db
|   |-- telecom_guide.pdf
|-- chroma_store/       # Persisted Chroma vector database, ignored by git
|-- pyproject.toml
|-- uv.lock
|-- .env.example
```

## Setup

Install dependencies with `uv`:

```bash
uv sync
```

Or with pip:

```bash
pip install -e .
```

Create a `.env` file:

```bash
cp .env.example .env
```

Fill in the required keys:

```text
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
```

## Ingest Data

Run these once to create `chroma_store/`:

```bash
python ingest_faq.py
python ingest_tickets.py
python ingest_pdf.py
```

The ingestion scripts resolve paths relative to this project folder, so they also work when launched from the parent course directory.

## Run The App

Streamlit:

```bash
streamlit run app.py
```

The sidebar includes:

- a memory ON/OFF toggle,
- sample questions,
- a clear conversation button.

CLI:

```bash
python main.py
```

The CLI asks whether to use conversation memory before starting the chat. Press Enter to keep the default ON behavior.

## Memory Behavior

When memory is ON, the app sends recent chat history into the prompt while retrieval still uses only the current user question.

When memory is OFF, the app answers each question independently.

## Citations

Retrieved context is labeled before it reaches the LLM:

- FAQ: `[FAQ: faq_id=<id>, category=<category>]`
- Ticket: `[Ticket: <ticket_id>, category=<category>]`
- Guide: `[Guide: page <page>, chunk <chunk_index>]`

The system prompt instructs the model to cite factual claims with these labels.

## Confidence Fallback

The retriever uses `similarity_search_with_score()` for FAQs, tickets, and guide chunks. Results with Chroma distance scores above `1.2` are filtered out.

If no result is at or below the threshold, the LLM is skipped and the app returns:

```text
I don't know based on the available support knowledge. Please call 611 for help.
```

Tune `SIMILARITY_THRESHOLD` in `rag_chain.py` if evaluation or real usage shows the threshold is too strict or too loose.

## Evaluate Retrieval

Run:

```bash
python eval_retrieval.py
```

The script tests 10 hand-crafted questions against expected resolved ticket IDs and reports top-3 recall.

Example output:

```text
Evaluating ticket retrieval top-3 recall

01. PASS expected=TK-001 retrieved=['TK-001', 'TK-008', 'TK-002']
...
Top-3 recall: 10/10 = 100%
```

## GitHub

This project is intended to be published as a private GitHub repository named `Telecom-Support-Chat`.

Recommended steps:

```bash
git init
git add .
git commit -m "Build telecom support chat RAG app"
gh repo create Telecom-Support-Chat --private --source=. --remote=origin --push
```

The `.gitignore` excludes `.env`, virtual environments, Python caches, Streamlit secrets, and `chroma_store/`.
