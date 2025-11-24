# Multimodal RAG System (Assignment 3)

This repository contains an implementation scaffold for a Retrieval-Augmented Generation (RAG) system that handles multimodal PDF documents (text + images). The project implements parsing, OCR, embeddings, FAISS-based retrieval, LLM integration, and a Streamlit UI.

Quick start

- Copy your OpenAI key into environment variables (Windows PowerShell):

```powershell
$env:OPENAI_API_KEY="your_key_here"
```

- Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

- Run the Streamlit demo (after indexing data):

```powershell
streamlit run ui/app.py
```

Notes
- See `docs/report.tex` for the LNCS report skeleton.
- Put the PDFs in the existing `Task_1/Data/` folder; this scaffold will parse those files.
- On Windows, set `TESSERACT_CMD` in the environment to the path of `tesseract.exe` if using OCR.

What's next
- Run the parser to extract text, tables, and images from the provided PDFs.
