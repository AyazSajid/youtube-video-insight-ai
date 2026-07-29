import streamlit as st
from dotenv import load_dotenv
load_dotenv()

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound, VideoUnavailable
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate

st.title("🎥 Video Insight AI")
st.write("Paste a YouTube video link to extract insights and ask questions about its content.")
def extract_video_id(url):
    url = url.strip()  
    if "v=" in url:
        return url.split("v=")[1].split("&")[0].strip()
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[1].split("?")[0].strip()
    return url

video_url = st.text_input("Enter YouTube Video URL or ID:")

if video_url:
    video_id = extract_video_id(video_url)

    if "video_id" not in st.session_state or st.session_state.video_id != video_id:
        with st.spinner("Fetching and processing transcript..."):
            try:
                ytt_api = YouTubeTranscriptApi()
                transcript_list = ytt_api.fetch(video_id, languages=["en", "hi"])
                transcript = " ".join(chunk.text for chunk in transcript_list)

                splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                chunks = splitter.split_text(transcript)

                embedding_model = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )

                documents = [Document(page_content=chunk) for chunk in chunks]
                vector_store = FAISS.from_documents(documents, embedding_model)
                retriever = vector_store.as_retriever(search_kwargs={"k": 3})

                st.session_state.video_id = video_id
                st.session_state.retriever = retriever
                st.success(f"Ready! {len(chunks)} chunks processed.")

            except Exception as e:
                st.error(f"Error: {str(e)}")

    if "retriever" in st.session_state:
        question = st.text_input("Type your question here:")

        if question:
            with st.spinner("Generating answer..."):
                relevant_docs = st.session_state.retriever.invoke(question)
                context = "\n\n".join([doc.page_content for doc in relevant_docs])

                prompt = ChatPromptTemplate.from_template(
                    """Answer the question based on the video transcript context below.
If the answer is not found in the context, say "This information is not in the transcript."

Context:
{context}

Question: {question}

Answer:"""
                )

                llm = ChatGroq(model="llama-3.3-70b-versatile")
                chain = prompt | llm
                response = chain.invoke({"context": context, "question": question})

                st.write("### Answer:")
                st.write(response.content)