# Document Q&A Bot (RAG with Gemini + ChromaDB)

A Retrieval-Augmented Generation (RAG) pipeline that answers questions about
your own PDF/DOCX documents, grounded with source citations, using Google
Gemini for generation and embeddings, and ChromaDB as a local vector store.

## Prerequisites

- Python 3.11+
- A Gemini API key — get one free at https://aistudio.google.com/apikey
- VS Code with the **Python** extension (Microsoft) installed

## Setup

1. **Open this folder in VS Code**
   `File > Open Folder...` and select this project directory.

2. **Create and activate a virtual environment**

   ```bash
   python -m venv venv
   ```

   Activate it:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

   In VS Code: `Ctrl+Shift+P` -> "Python: Select Interpreter" -> choose the
   one inside `./venv` so the terminal auto-activates it.

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Add your API key**

   Open `.env` and replace the placeholder:

   ```
   GEMINI_API_KEY=your_actual_key_here
   ```

5. **Add source documents**

   Drop 4-5 PDF/DOCX files into the `data/` folder.

## Usage

Run all commands from inside the `src/` folder.

**Step 1 - Ingest documents (builds the vector DB, run once per document set):**

```bash
cd src
python ingest.py
```

**Step 2 - Ask questions via CLI:**

```bash
python main.py
```

**Optional - Streamlit web UI:**

```bash
streamlit run app.py
```

## Project Structure

```
document-qa-bot/
├── .env                  # Your API key (not committed to git)
├── .gitignore
├── README.md
├── requirements.txt
├── data/                 
├── db/                   
└── src/
    ├── __init__.py
    ├── config.py         
    ├── ingest.py         
    ├── query.py          
    ├── main.py           
    └── app.py            
```

## How it works

1. **Ingest** (`ingest.py`): reads PDFs/DOCX from `data/`, extracts text
   page-by-page, splits it into overlapping chunks, embeds each chunk with
   Gemini's `text-embedding-004`, and stores everything in a local ChromaDB
   instance under `db/`.
2. **Query** (`query.py`): embeds your question with the same model, retrieves
   the top-k most similar chunks, and feeds them to `gemini-2.5-flash-preview-09-2025`
   with a strict grounding prompt so it only answers from your documents and
   cites sources.
