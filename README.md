# 📄 Local LLM Document Intelligence (RAG)

An end-to-end **Retrieval-Augmented Generation (RAG)** system that enables
natural-language question answering over multiple PDF documents using a **fully local LLM stack**.

## 🚀 Features

- 🧠 Local Llama-3 powered question answering (no API cost)
- 📚 Multi-PDF knowledge base with FAISS vector store
- 💾 Persistent embeddings for fast reload
- 💬 Conversation memory (context-aware chat)
- 🌐 Streamlit interactive web UI
- 📊 RAG evaluation metrics (relevance, faithfulness, completeness)

## 🏗️ Architecture

**Pipeline:**

PDF → Text Chunking → Embeddings → FAISS Vector DB →  
Retriever → Prompt + Memory → Local LLM → Answer → Evaluation

## 🛠️ Tech Stack

- Python, Streamlit
- LangChain (core, community, ollama)
- Ollama + Llama-3 (local inference)
- FAISS vector database

## ▶️ Run Locally

```bash
# create venv
python -m venv venv
source venv/bin/activate

# install deps
pip install -r requirements.txt

# start ollama
ollama serve

# run app
streamlit run app.py
```

## 📊 Evaluation

Run:

```bash
python evaluate.py
```

Outputs quantitative RAG quality scores.

## 🎯 Use Case

Local **enterprise document assistant** for:

- research papers
- company knowledge bases
- academic notes
- offline AI environments

## 📸 Demo

_Add screenshot in `screenshots/ui.png`_

## 👨‍💻 Author

**Saksham Pratap Singh**
