# Telecom Support Chat

Telecom Support Chat is a Retrieval-Augmented Generation (RAG) customer care assistant for telecom support. It answers customer questions about mobile data, signal problems, billing, SIM issues, roaming, account access, and device support by retrieving relevant context from local knowledge sources before calling the LLM.

## What It Does

- Provides a Streamlit chat app and a CLI chat app.
- Retrieves support context from FAQs, resolved tickets, and a telecom guide.
- Lets users turn conversation memory ON or OFF.
- Adds source citations to answers so users can see whether information came from an FAQ, ticket, or guide page.
- Uses confidence fallback logic to avoid answering unsupported questions.
- Includes a small retrieval evaluation script for ticket top-3 recall.

## Architecture

```text
User question
     |
     v
Scored Chroma retrieval
  |-- FAQ entries from data/faq.csv
  |-- Resolved tickets from data/tickets.db
  |-- Guide chunks from data/telecom_guide.pdf
     |
     v
Score threshold filter
     |
     |-- No confident result -> canned 611 fallback
     |
     v
Prompt with optional memory and cited context
     |
     v
Qwen3-32B on Groq
     |
     v
Answer with source citations
```

**Embedding model:** `sentence-transformers/all-MiniLM-L6-v2`  
**LLM:** `qwen/qwen3-32b` through Groq

## Project Structure

```text
11_project_telecom_chatbot/
|-- app.py              # Streamlit web UI
|-- main.py             # CLI entry point
|-- rag_chain.py        # RAG chain, memory handling, citations, fallback
|-- retriever.py        # Scored Chroma retrieval helpers
|-- eval_retrieval.py   # Ticket retrieval quality evaluator
|-- ingest_faq.py       # Loads data/faq.csv into the faq collection
|-- ingest_tickets.py   # Loads data/tickets.db into the tickets collection
|-- ingest_pdf.py       # Loads data/telecom_guide.pdf into the guides collection
|-- data/
|   |-- faq.csv
|   |-- tickets.db
|   |-- telecom_guide.pdf
|-- chroma_store/       # Local Chroma database, generated after ingestion
|-- pyproject.toml
|-- uv.lock
|-- .env.example
```

## Setup

Install dependencies:

```bash
uv sync
```

Or use pip:

```bash
pip install -e .
```

Create a `.env` file from the sample:

```bash
cp .env.example .env
```

Add your API keys:

```text
GROQ_API_KEY=your_groq_api_key_here
HF_TOKEN=your_huggingface_token_here
```

## Build The Vector Store

Run the ingestion scripts once:

```bash
python ingest_faq.py
python ingest_tickets.py
python ingest_pdf.py
```

These scripts create `chroma_store/`. The paths are resolved relative to this project folder, so the scripts work whether you run them from this directory or from the parent course directory.

## Run The Streamlit App

```bash
streamlit run app.py
```

The sidebar contains:

- a conversation memory toggle,
- sample support questions,
- a clear conversation button.

Memory is ON by default. When memory is OFF, each question is answered independently.

## Run The CLI App

```bash
python main.py
```

The CLI asks whether to use conversation memory before the chat starts. Press Enter to keep memory ON.

## Sample Questions

Use these questions to test the app after building the vector store. They come from `data/faq.csv` and cover the main support categories.

**Data**

- How do I check my current data balance?
- Why is my mobile internet so slow?
- How do I set up a personal hotspot?

**Connectivity**

- How do I activate 4G/LTE on my phone?
- What should I do if I have no signal at home?
- How do I report a network outage?
- How do I check if there is a network outage in my area?

**Voice**

- My calls keep dropping. What should I do?
- How do I enable Wi-Fi calling?
- What is VoLTE and how do I enable it?
- How do I block unwanted calls and texts?

**Roaming**

- Why am I unable to make international calls?
- How do I activate international roaming?
- What are the roaming charges in the EU?

**SIM**

- How do I replace a lost or stolen SIM card?
- How long does SIM activation take?
- Can I keep my number when switching to your network?
- My phone shows SIM not detected after a restart. What should I do?

**Billing**

- How do I upgrade my plan?
- When is my bill due?
- Why is my bill higher than usual?
- How do I set up autopay?
- How do I get an itemised bill?

**Device And Account**

- How do I unlock my phone for use on another network?
- How do I contact customer support?

## Memory Behavior

When memory is ON, recent chat messages are included in the prompt so follow-up questions can refer to previous turns.

Retrieval always uses the current customer question only. This keeps search focused while still allowing the LLM to understand conversation context.

When memory is OFF, the prompt receives no prior conversation history.

## Source Citations

Retrieved context is labeled before it is sent to the model:

- FAQ: `[FAQ: faq_id=<id>, category=<category>]`
- Ticket: `[Ticket: <ticket_id>, category=<category>]`
- Guide: `[Guide: page <page>, chunk <chunk_index>]`

The system prompt instructs the model to cite factual claims with these labels.

## Confidence Fallback

The retriever uses `similarity_search_with_score()` across the FAQ, tickets, and guide collections. Results are filtered using `SIMILARITY_THRESHOLD` in `rag_chain.py`.

Default threshold:

```text
1.2
```

If no retrieved result is at or below that score, the LLM is skipped and the app returns:

```text
I don't know based on the available support knowledge. Please call 611 for help.
```

This prevents the assistant from inventing answers for questions outside the support knowledge base.

## Evaluate Retrieval

Run:

```bash
python eval_retrieval.py
```

The evaluator checks 10 hand-crafted customer questions against expected resolved ticket IDs. It reports whether the expected ticket appears in the top 3 ticket results.

Example:

```text
Evaluating ticket retrieval top-3 recall

01. PASS expected=TK-001 retrieved=['TK-001', 'TK-008', 'TK-005']
...
Top-3 recall: 10/10 = 100%
```

## Review And Test Checklist

Before using the app, run:

```bash
python -m py_compile app.py main.py rag_chain.py retriever.py eval_retrieval.py
python eval_retrieval.py
```

Recommended smoke tests:

- Ask a known support question such as `I was charged for roaming but had a bundle active`.
- Confirm the answer includes ticket or guide citations.
- Ask an unrelated question and confirm the 611 fallback appears.
- Toggle memory OFF in Streamlit and confirm follow-up questions no longer use prior chat context.

## Notes

- `chroma_store/` is generated locally and ignored by git.
- `.env` is ignored by git and should not be committed.
- Re-run the matching ingestion script whenever a source file changes.
