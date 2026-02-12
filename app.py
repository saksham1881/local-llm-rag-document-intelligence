import os
import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


st.set_page_config(page_title="Local RAG Chat", page_icon="🤖")
st.title("📚 Multi-Document Local AI Chat (RAG)")


VECTOR_DB_PATH = "vectorstore"


# ---------------- BUILD / LOAD VECTOR DB ---------------- #
def build_or_load_vectorstore(pdf_paths):
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Load existing DB if present
    if os.path.exists(VECTOR_DB_PATH):
        return FAISS.load_local(VECTOR_DB_PATH, embeddings, allow_dangerous_deserialization=True)

    # Otherwise build new
    all_docs = []
    for path in pdf_paths:
        loader = PyPDFLoader(path)
        all_docs.extend(loader.load())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1200,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(all_docs)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(VECTOR_DB_PATH)

    return vectorstore


# ---------------- CREATE RAG CHAIN ---------------- #
def create_rag_chain(vectorstore):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

    llm = ChatOllama(
        model="llama3",
        temperature=0.2,
        num_predict=700,
    )

    prompt = ChatPromptTemplate.from_template(
        """
You are an expert AI tutor.

Use the conversation history AND the provided context to answer.

RULES:
- Answer strictly from the document context.
- If listing types → list ALL.
- Provide clear, structured explanations.

Chat History:
{history}

Context:
{context}

Question:
{question}
"""
    )

    rag_chain = (
        {
            "context": RunnableLambda(lambda x: retriever.invoke(x["question"])),
            "question": RunnableLambda(lambda x: x["question"]),
            "history": RunnableLambda(lambda x: x["history"]),
        }
        | prompt
        | llm
    )

    return rag_chain


# ---------------- STREAMLIT UI ---------------- #
uploaded_files = st.file_uploader("Upload one or more PDFs", type="pdf", accept_multiple_files=True)

if uploaded_files:
    os.makedirs("temp_docs", exist_ok=True)

    pdf_paths = []
    for file in uploaded_files:
        path = os.path.join("temp_docs", file.name)
        with open(path, "wb") as f:
            f.write(file.read())
        pdf_paths.append(path)

    if "rag_chain" not in st.session_state:
        with st.spinner("🔍 Building knowledge base..."):
            vectorstore = build_or_load_vectorstore(pdf_paths)
            st.session_state.rag_chain = create_rag_chain(vectorstore)

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Show chat history
    for role, msg in st.session_state.chat_history:
        st.chat_message(role).write(msg)

    # Chat input
    query = st.chat_input("Ask something about your documents...")

    if query:
        st.chat_message("user").write(query)

        history_text = "\n".join(
            [f"{role}: {msg}" for role, msg in st.session_state.chat_history]
        )

        with st.spinner("🤖 Thinking..."):
            response = st.session_state.rag_chain.invoke(
                {"question": query, "history": history_text}
            )

        answer = response.content

        st.chat_message("assistant").write(answer)

        st.session_state.chat_history.append(("user", query))
        st.session_state.chat_history.append(("assistant", answer))
