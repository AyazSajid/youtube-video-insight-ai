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
#  e40e3b5ed1ccbc4e7a78f7bf49264e30  J5_-l7WIO_w
video_id = "J5_-l7WIO_w"  # put your working video ID here

try:
    # ---- Step 1a: Fetch transcript ----
    ytt_api = YouTubeTranscriptApi()
    transcript_list = ytt_api.fetch(video_id, languages=["en", "hi"])
    transcript = " ".join(chunk.text for chunk in transcript_list)

    # ---- Step 1b: Chunking ----
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_text(transcript)
    print(f"Total chunks created: {len(chunks)}")

    # ---- Step 2: Embeddings ----
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ---- Step 3: Vector Store + Retriever ----
    documents = [Document(page_content=chunk) for chunk in chunks]
    vector_store = FAISS.from_documents(documents, embedding_model)
    retriever = vector_store.as_retriever(search_kwargs={"k": 3})
    print("Vector store ready! You can now ask questions.\n")

    # ---- Step 4: RAG function ----
    def ask_question(question):
        relevant_docs = retriever.invoke(question)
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
        return response.content

    # ---- Step 5: Interactive Chat Loop ----
    print("Type 'exit' or 'quit' to end the chat.\n")
    while True:
        user_question = input("Your question: ")
        if user_question.lower() in ["exit", "quit"]:
            print("Chat ended. Thank you!")
            break
        answer = ask_question(user_question)
        print(f"Answer: {answer}\n")

except TranscriptsDisabled:
    print("No captions available for this video.")
except NoTranscriptFound:
    print("Requested language transcript not found.")
except VideoUnavailable:
    print("This video is no longer available.")