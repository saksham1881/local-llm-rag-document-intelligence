from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough


PDF_PATH = "data/FALLSEM2025-26_VL_BCSE408L_00100_TH_2025-07-28_Module-I.pdf"


def create_rag_chain():
    # Load PDF
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,        # slightly larger chunks → better context
        chunk_overlap=100,
    )
    chunks = splitter.split_documents(documents)

    # Local embeddings
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

    # Vector database
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})  # fetch more context

    # Local LLM with tuned settings
    llm = ChatOllama(
        model="llama3",
        temperature=0.3,   # logical answers
        num_predict=512,   # longer responses
    )

    # Strong prompt for detailed explanations
    prompt = ChatPromptTemplate.from_template(
        """
You are an expert AI tutor.

Use the provided context to give a **clear, detailed, well-structured explanation**.

Rules:
- Explain in simple student-friendly language.
- Provide step-by-step understanding when possible.
- If the context is short, expand logically but DO NOT invent facts.
- Use bullet points or paragraphs for clarity.
- Answer in at least 5–8 meaningful sentences.

Context:
{context}

Question:
{question}
"""
    )

    # Modern RAG chain
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
    )

    return rag_chain


def main():
    rag_chain = create_rag_chain()

    print("\n📄 LOCAL RAG READY — Ask questions about your PDF (type 'exit' to quit)\n")

    while True:
        query = input("You: ")

        if query.lower() == "exit":
            break

        response = rag_chain.invoke(query)
        print(f"\nAI:\n{response.content}\n")


if __name__ == "__main__":
    main()
