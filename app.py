# ================================
# MODERN LangChain Summarizer (HF only)
# ================================
import api_keys
import re
import os
import requests
import tempfile
import validators
import streamlit as st

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import NoTranscriptFound

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEndpoint
from langchain_core.prompts import ChatPromptTemplate
from huggingface_hub import InferenceClient
from langchain_community.document_loaders import (
    UnstructuredURLLoader,
    PyPDFLoader,
    UnstructuredFileLoader,
)

# ---------------- STREAMLIT UI ----------------
st.set_page_config(
    page_title="Summarize YT / Web / PDF",
    page_icon="🦜",
)

st.title("🦜 Summarize YouTube, Website, or PDF (Hugging Face)")
url = st.text_input("Enter URL")

# ---------------- HUGGING FACE LLM ----------------
# Base LLM (text generation endpoint)
llm = HuggingFaceEndpoint(
    model="google/flan-t5-large",
    temperature=0.7,
    max_new_tokens=512,
)

# ---------------- PROMPT ----------------
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant that summarizes content clearly."),
    ("human", "Summarize the following content in under 300 words:\n\n{content}")
])

chain = prompt | llm

# ---------------- YOUTUBE TRANSCRIPT ----------------
def load_youtube_transcript(url: str):
    match = re.search(r"(?:v=|youtu\.be/)([^&?/]+)", url)
    if not match:
        raise ValueError("Invalid YouTube URL")

    video_id = match.group(1)
    transcript_list = YouTubeTranscriptApi().list(video_id)

    transcript = None

    # Priority order: English → Hindi → anything available
    for langs in (["en"], ["hi"]):
        try:
            transcript = transcript_list.find_generated_transcript(langs)
            break
        except NoTranscriptFound:
            pass

    if transcript is None:
        transcript = next(iter(transcript_list))

    text = " ".join(chunk.text for chunk in transcript.fetch())
    return [Document(page_content=text)]

# ---------------- GOOGLE DRIVE FILE ----------------
def load_google_drive_file(url: str):
    match = re.search(r"/d/([^/]+)", url)
    if not match:
        raise ValueError("Invalid Google Drive URL")

    file_id = match.group(1)
    download_url = f"https://drive.google.com/uc?export=download&id={file_id}"

    response = requests.get(download_url, timeout=20)
    content_type = response.headers.get("Content-Type", "").lower()

    if response.status_code != 200 or "text/html" in content_type:
        raise PermissionError("File not accessible. Set sharing to Viewer.")

    suffix = ".pdf" if "application/pdf" in content_type else ".docx"

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as f:
        f.write(response.content)
        path = f.name

    try:
        loader = PyPDFLoader(path) if suffix == ".pdf" else UnstructuredFileLoader(path)
        return loader.load()
    finally:
        os.unlink(path)

# ---------------- BUTTON ----------------
if st.button("Summarize"):
    if not validators.url(url):
        st.error("Please enter a valid URL")
        st.stop()

    with st.spinner("Loading content..."):
        try:
            # -------- LOAD CONTENT --------
            if "youtube.com" in url or "youtu.be" in url:
                docs = load_youtube_transcript(url)

            elif "drive.google.com" in url:
                docs = load_google_drive_file(url)

            elif url.lower().endswith(".pdf"):
                docs = PyPDFLoader(url).load()

            else:
                docs = UnstructuredURLLoader(
                    urls=[url],
                    headers={"User-Agent": "Mozilla/5.0"},
                ).load()

            if not docs or not docs[0].page_content.strip():
                st.error("No readable content found.")
                st.stop()

            # -------- SUMMARIZE --------
            content = "\n\n".join(d.page_content for d in docs)
            result = chain.invoke({"content": content})

            st.success(result)

        except Exception as e:
            st.exception(e)