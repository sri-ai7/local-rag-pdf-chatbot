from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma


# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


def load_pdfs():
    """Load PDF files from the data folder."""

    documents = []

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        print("No PDF files found in the data folder.")
        return documents

    for pdf_file in pdf_files:
        print(f"Loading PDF: {pdf_file.name}")

        loader = PyPDFLoader(str(pdf_file))
        documents.extend(loader.load())

    print(f"Successfully loaded {len(documents)} pages.")
    return documents


def split_documents(documents):
    """Split PDF documents into smaller chunks."""

    text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)

    chunks = text_splitter.split_documents(documents)

    print(f"Created {len(chunks)} text chunks.")
    return chunks


def create_vectorstore(chunks):
    print("Loading Ollama embedding model...")

    embeddings = OllamaEmbeddings(
        model="nomic-embed-text"
    )

    print("Creating ChromaDB vector database...")


    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(VECTORSTORE_DIR),
        collection_name="pdf_documents"
    )

    print("Vector database created successfully!")

    return vectorstore


def main():

    print("Starting PDF ingestion...")

    documents = load_pdfs()

    if not documents:
        return

    chunks = split_documents(documents)

    if not chunks:
        print("No text chunks were created.")
        return

    create_vectorstore(chunks)

    print("\nPDF ingestion completed successfully!")


if __name__ == "__main__":
    main()
