# YouTube Video Q&A

Ask questions about a YouTube video using its captions. The Streamlit app
indexes transcript excerpts with Gemini embeddings and FAISS, then streams
answers grounded in the retrieved excerpts.

## Run locally on Windows

Use Python 3.13 and a Google API key with access to the Gemini chat and
embedding models configured in `rag.py`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Open `.env` and replace the placeholder with your Google API key. Then start
the app.

```powershell
.\.venv\Scripts\python.exe -m streamlit run frontend.py
```

Open the local URL Streamlit prints. Paste a YouTube link, select **Load
video**, and ask a question. The video needs captions in English, Telugu, or
Hindi. The first load fetches and indexes the transcript.
