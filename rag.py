from collections.abc import Iterator
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import (
    TranscriptsDisabled,
    YouTubeTranscriptApi,
    YouTubeTranscriptApiException,
)

load_dotenv()


def youtube_id_generator(url: str) -> str:
    parsed_url = urlparse(url.strip())
    hostname = (parsed_url.hostname or "").lower()

    if hostname == "youtu.be":
        video_id = parsed_url.path.strip("/").split("/")[0]
    elif hostname == "youtube.com" or hostname.endswith(".youtube.com"):
        if parsed_url.path == "/watch":
            video_id = parse_qs(parsed_url.query).get("v", [""])[0]
        else:
            path_parts = parsed_url.path.strip("/").split("/")
            if len(path_parts) > 1 and path_parts[0] in {"embed", "live", "shorts"}:
                video_id = path_parts[1]
            else:
                video_id = ""
    else:
        video_id = ""

    if not video_id:
        raise ValueError("Enter a valid YouTube video URL.")

    return video_id


def prepare_video(video_url: str) -> BaseRetriever:
    return prepare_video_by_id(youtube_id_generator(video_url))


def prepare_video_by_id(video_id: str) -> BaseRetriever:
    try:
        transcript_chunks = YouTubeTranscriptApi().fetch(
            video_id, languages=["en", "te","hi"]
        )
    except TranscriptsDisabled as exc:
        raise RuntimeError(
            "This YouTube video does not have transcripts enabled."
        ) from exc
    except YouTubeTranscriptApiException as exc:
        raise RuntimeError(f"Could not load the YouTube transcript: {exc}") from exc

    transcript = " ".join(chunk.text for chunk in transcript_chunks)
    if not transcript.strip():
        raise RuntimeError("No transcript text was found for this video.")

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    documents = splitter.create_documents([transcript])
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2",
        output_dimensionality=1536,
    )
    vector_store = FAISS.from_documents(documents, embeddings)
    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )


def create_answer_chain():
    prompt = PromptTemplate(
        template="""You are a helpful assistant.
Answer only from the context provided. If the context is insufficient, say
"I don't have enough information to answer."
Keep the answer concise unless the question asks for detail.
Context: {context}
Question: {question}
""",
        input_variables=["context", "question"],
    )
    return (
        prompt
        | ChatGoogleGenerativeAI(
            model="gemini-3.8-flash",
            thinking_level="low",
            timeout=50,
            max_retries=1,  # The Google SDK counts the initial attempt.
        )
        | StrOutputParser()
    )


def stream_from_context(chain, documents: list[Document], question: str) -> Iterator[str]:
    context = "\n\n---\n\n".join(document.page_content for document in documents)
    if not context.strip():
        yield "I don't have enough information to answer."
        return
    yield from chain.stream({"context": context, "question": question})


def stream_answer(retriever: BaseRetriever, question: str) -> Iterator[str]:
    documents = retriever.invoke(question)
    yield from stream_from_context(create_answer_chain(), documents, question)
