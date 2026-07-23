from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import SystemMessage, HumanMessage

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore

from langchain_community.document_loaders import (
    PyPDFDirectoryLoader,
    DirectoryLoader,
    TextLoader,
)

from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

# -------------------------------
# Initialize LLM
# -------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash"
)

# -------------------------------
# Load Documents
# -------------------------------

directory = "my_documents"

print("Loading documents...")

pdf_loader = PyPDFDirectoryLoader(directory)
pdf_docs = pdf_loader.load()

text_loader = DirectoryLoader(
    directory,
    glob="**/*.txt",
    loader_cls=TextLoader,
)

text_docs = text_loader.load()

docs = pdf_docs + text_docs

print(f"Loaded {len(docs)} documents")

# -------------------------------
# Split Documents
# -------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
)

chunks = splitter.split_documents(docs)

print(f"Created {len(chunks)} chunks")

# -------------------------------
# Embeddings
# -------------------------------

print("Creating embeddings...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

vector_store = InMemoryVectorStore(embeddings)

vector_store.add_documents(chunks)

print("Vector store ready!")

# -------------------------------
# Retrieval Function
# -------------------------------

def retrieve_context(query: str, k: int = 6):
    retrieved_docs = vector_store.similarity_search(query, k=k)

    context = "\n\n".join(
        doc.page_content
        for doc in retrieved_docs
    )

    return context

# -------------------------------
# Chat Loop
# -------------------------------

while True:

    user_input = input("\nEnter your question: ")

    if user_input.lower() in ["exit", "quit"]:
        break

    context = retrieve_context(user_input)

    system_prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the context below.

If the answer is not present in the context, say:
"I couldn't find that information in the provided documents."

Context:

{context}
"""

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_input),
    ]

    response = llm.invoke(messages)

    print("\nAnswer:\n")
    print(response)