
from pathlib import Path
import tempfile
import os
import hashlib

import streamlit as st
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project paths
BASE_DIR = Path(__file__).resolve().parent
VECTORSTORE_DIR = BASE_DIR / "vectorstore"


# Streamlit configuration
st.set_page_config(
    page_title="Local RAG Chatbot",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Chat with Your PDF")
st.write("Upload your PDFs and ask questions using Llama 3.")


# Load models
@st.cache_resource
def load_embeddings():
    return OllamaEmbeddings(model="nomic-embed-text")


@st.cache_resource
def load_vectorstore():
    return Chroma(
        persist_directory=str(VECTORSTORE_DIR),
        embedding_function=load_embeddings(),
        collection_name="pdf_documents"
    )


@st.cache_resource
def load_llm():
    return ChatOllama(
        model="llama3",
        temperature=0
    )


try:
    embeddings = load_embeddings()
    vectorstore = load_vectorstore()
    llm = load_llm()

except Exception as e:
    st.error(f"Could not load models or database: {e}")
    st.stop()


# Initialize session state
if "uploaded_hashes" not in st.session_state:
    st.session_state.uploaded_hashes = set()

if "uploader_version" not in st.session_state:
    st.session_state.uploader_version = 0

if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_general_question" not in st.session_state:
    st.session_state.pending_general_question = None


# PDF upload section
st.subheader("📄 Upload your PDF files")

uploaded_files = st.file_uploader(
    "Choose PDF files",
    type=["pdf"],
    accept_multiple_files=True,
    key=f"pdf_uploader_{st.session_state.uploader_version}"
)


# Process uploaded PDFs
if st.button("Process uploaded PDFs"):

    if not uploaded_files:
        st.warning("Please upload at least one PDF.")

    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=800,
            chunk_overlap=150,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        for uploaded_file in uploaded_files:

            file_bytes = uploaded_file.getvalue()
            file_hash = hashlib.sha256(file_bytes).hexdigest()

            if file_hash in st.session_state.uploaded_hashes:
                st.info(f"{uploaded_file.name} was already processed.")
                continue

            temp_path = None

            try:
                with tempfile.NamedTemporaryFile(
                    suffix=".pdf",
                    delete=False
                ) as temp_file:

                    temp_file.write(file_bytes)
                    temp_path = temp_file.name

                loader = PyPDFLoader(temp_path)
                documents = loader.load()

                for doc in documents:
                    doc.metadata["source"] = uploaded_file.name
                    doc.metadata["uploaded_by_user"] = True

                chunks = splitter.split_documents(documents)

                if chunks:
                    vectorstore.add_documents(chunks)

                    st.session_state.uploaded_hashes.add(file_hash)

                    st.success(
                        f"✅ {uploaded_file.name} processed successfully! "
                        f"Created {len(chunks)} text chunks."
                    )

                else:
                    st.warning(
                        f"No readable text found in {uploaded_file.name}."
                    )

            except Exception as e:
                st.error(
                    f"Error processing {uploaded_file.name}: {e}"
                )

            finally:
                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)


# Clear uploaded documents
if st.button("🗑️ Clear Uploaded Documents"):

    try:
        vectorstore.delete(
            where={"uploaded_by_user": True}
        )

        st.session_state.uploaded_hashes = set()
        st.session_state.messages = []
        st.session_state.pending_general_question = None

        st.session_state.uploader_version += 1
        st.session_state.clear_message = True

        st.rerun()

    except Exception as e:
        st.error(f"Could not clear documents: {e}")


if st.session_state.get("clear_message", False):
    st.success("Uploaded documents cleared successfully!")
    st.session_state.clear_message = False



# ---------------- CHAT SECTION ----------------

FALLBACK_MESSAGE = (
    "This question appears to be outside the scope of your uploaded PDFs. "
    "Would you like me to explain this topic using general knowledge?"
)

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# If the user has a pending general knowledge question
if st.session_state.pending_general_question is not None:

    st.info(FALLBACK_MESSAGE)

    col1, col2 = st.columns(2)

    with col1:
        if st.button("Yes", key="general_yes"):
            original_question = st.session_state.pending_general_question

            with st.chat_message("assistant"):
                with st.spinner("Preparing a general explanation..."):
                    response = llm.invoke(
                        f"""
                        Answer the following question using general knowledge.
                        Do not use uploaded PDFs.
                        Give a clear and beginner-friendly answer.

                        Question: {original_question}
                        """
                    )

                    answer = response.content
                    st.markdown(answer)

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

            st.session_state.pending_general_question = None
            st.rerun()

    with col2:
        if st.button("No", key="general_no"):
            answer = (
                "No problem! Please ask another question about your PDFs."
            )

            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )

            st.session_state.pending_general_question = None
            st.rerun()


# Normal PDF question answering
else:

    question = st.chat_input("Ask something about your PDF...")

    if question:

        st.session_state.messages.append(
            {"role": "user", "content": question}
        )

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Checking your PDFs..."):

                retriever = vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": 5}
                )

                documents = retriever.invoke(question)

                context = "\n\n".join(
                    f"""
                    Source: {doc.metadata.get('source', 'Unknown PDF')}
                    Page: {doc.metadata.get('page', 'Unknown')}
                    Content: {doc.page_content}
                    """
                    for doc in documents
                )

                # First check whether the PDF contains the answer
                check_prompt = f"""
                You are a strict PDF information checker.

                Decide whether the PDF context explicitly contains
                enough information to answer the user's question.

                Rules:
                1. Answer YES only if the context directly contains
                   the answer or clearly explains it.
                2. Answer NO if the context is unrelated.
                3. Do not use general knowledge.
                4. Do not guess or make assumptions.
                5. Return ONLY YES or NO.

                PDF CONTEXT:
                {context}

                USER QUESTION:
                {question}

                Is the answer explicitly supported by the PDF context?
                """

                check_response = llm.invoke(check_prompt)
                decision = check_response.content.strip().upper()

                if not documents or decision != "YES":

                    answer = FALLBACK_MESSAGE

                    st.session_state.pending_general_question = question

                else:

                    # Answer using PDF context only
                    answer_prompt = f"""
                    You are an accurate PDF question-answering assistant.

                    Answer the question using ONLY the provided PDF context.
                    Do not add outside knowledge.
                    If the context does not contain the answer, say:
                    {FALLBACK_MESSAGE}

                    PDF CONTEXT:
                    {context}

                    USER QUESTION:
                    {question}

                    ANSWER:
                    """

                    response = llm.invoke(answer_prompt)
                    answer = response.content

                    if "outside the scope of your uploaded PDFs" in answer.lower():
                        st.session_state.pending_general_question = question
                        answer = FALLBACK_MESSAGE

                    else:
                        st.markdown(answer)

                        st.markdown("**Sources:**")

                        for doc in documents:
                            source = Path(
                                doc.metadata.get(
                                    "source", "Unknown PDF"
                                )
                            ).name

                            page = doc.metadata.get("page", "Unknown")

                            if isinstance(page, int):
                                page += 1

                            st.write(f"- {source} — Page {page}")

            if answer == FALLBACK_MESSAGE:
                st.markdown(answer)

        st.session_state.messages.append(
            {"role": "assistant", "content": answer}
        )

        # Show the Yes/No buttons immediately
        if st.session_state.pending_general_question is not None:
            st.rerun()

