# 📄 Contract Analyzer — RAG Demo

Upload a PDF contract → ask questions in natural language → AI answers from the document only.

## What is RAG?

Retrieval-Augmented Generation. Instead of AI answering from training data (which can hallucinate), RAG searches YOUR document for relevant sections, then generates an answer using only those sections.

## How It Works

1. PDF → extract text (PyPDF2)
2. Text → split into 300-word chunks with overlap
3. Chunks → stored in vector database (ChromaDB)
4. User asks question → vector DB finds relevant chunks
5. Relevant chunks + question → Claude generates answer
6. Answer cites specific sections from the document

## Quick Start

```bash
pip install streamlit requests PyPDF2 chromadb
streamlit run app.py
```

Click "Use Demo Contract" to try without uploading a file.

Powered by ChromaDB + Claude AI
