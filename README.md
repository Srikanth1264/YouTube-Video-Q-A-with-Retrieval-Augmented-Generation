# YouTube Video Q&A with Retrieval-Augmented Generation

Paste a YouTube link and ask questions about what was said in the video. The
app uses captions in English, Telugu, or Hindi and streams answers grounded in
the transcript excerpts it retrieves.

**Stack** · Python · Streamlit · LangChain · Google Gemini · FAISS

## Architecture

```mermaid
flowchart LR
    subgraph Load["Load a video"]
        A["YouTube URL"] --> B["Parse video ID and fetch captions"]
        B --> C["Split transcript into overlapping chunks"]
        C --> D["Embed chunks with Gemini"]
        D --> E[("In-memory FAISS index")]
    end
    subgraph Chat["Answer a question"]
        F["Question in Streamlit"] --> G["Embed question with Gemini"]
        G --> H["Find three similar transcript chunks"]
        H --> I["Build the LangChain prompt"]
        I --> J["Generate answer with Gemini"]
        J --> K["Stream answer text to Streamlit"]
    end
    E --> H
```

1. **Load and index.** The backend fetches captions, splits the transcript
   into chunks of 1,000 characters with 200 characters of overlap, and embeds
   them with `gemini-embedding-2`. FAISS stores the vectors in memory.
2. **Retrieve and generate.** Each question is embedded with the same model.
   FAISS searches locally for the three closest chunks. LangChain passes
   their text and the question to `gemini-3.8-flash`. The prompt instructs the
   model to answer from the excerpts and say when there is insufficient
   information.
3. **Stream the response.** Streamlit shows status during retrieval and
   generation, then renders answer text as it arrives. The first text can
   appear once retrieval finishes and Gemini starts emitting answer text.

## Project highlights

- **Reuse transcript indexes.** The cache is keyed by YouTube video ID so
  alternate links for the same video can share an index. Each session keeps
  its active retriever and reuses its Gemini generation chain.
- **Keep chat interactions focused.** A Streamlit fragment reruns the chat
  section independently of the video player when a user submits a question.
- **Handle service failures in the UI.** Chat shows distinct messages for
  Gemini unavailability, rate limits, and timeouts. Users can retry the
  failed question without adding a duplicate to the conversation.
- **Time the stages.** The app logs cold video preparation, retrieval, time
  from retrieval to first answer text, and total chat turn time. Gemini
  generation uses a 50-second request timeout and one attempt per submission.

## Code map

| File | Responsibility |
| --- | --- |
| [frontend.py](frontend.py) | Video form and player, retriever cache, chat state, streaming display, and retry UI |
| [rag.py](rag.py) | YouTube caption retrieval, transcript chunking, Gemini embeddings, FAISS retrieval, and the generation chain |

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
