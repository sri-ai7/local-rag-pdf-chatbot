
# 📚 Local RAG PDF Chatbot using Llama 3

## Project Overview

This project is a locally running PDF Question-Answering Chatbot built using Retrieval-Augmented Generation (RAG).

Users can upload multiple PDF documents and ask questions about their contents. The chatbot retrieves relevant information from the uploaded PDFs and generates answers using Llama 3.

If the answer is not available in the uploaded PDFs, users can choose whether they want an explanation using general knowledge.

## Features

- Upload multiple PDF files.
- Extract text from PDF documents.
- Split documents into smaller chunks.
- Generate embeddings using Ollama.
- Store document embeddings in ChromaDB.
- Ask questions about uploaded PDFs.
- Display source PDF names and page numbers.
- Detect questions outside uploaded PDF content.
- Yes/No option for general knowledge explanations.
- Run locally without cloud-based LLM APIs.
- Clear uploaded documents.

## Technologies Used

- Python
- Streamlit
- LangChain
- Ollama
- Llama 3
- Nomic Embed Text
- ChromaDB
- PyPDF

## Project Structure

```text
pdf project/
│
├── app.py
├── app_backup.py
├── ingest.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
├── vectorstore/
└── .venv/
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Open the project folder

```bash
cd pdf-project
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the virtual environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 6. Install Ollama

Download Ollama from:

https://ollama.com/

Download the required models:

```bash
ollama pull llama3
ollama pull nomic-embed-text
```

### 7. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## How to Use

1. Start the Streamlit application.
2. Upload one or more PDF files.
3. Click Process Uploaded PDFs.
4. Ask questions about the uploaded documents.
5. View answers with their source information.
6. If a question is outside the PDFs, choose Yes or No for a general explanation.

## Project Objective

The objective of this project is to develop a locally running intelligent document assistant using Retrieval-Augmented Generation (RAG), allowing users to interact with PDF documents through natural language questions.

## Author

srija dangeti

## Requirements

- Python 3.12
- Ollama
- Llama 3
- nomic-embed-text


## powershell
py -3.12 -m venv .venv312
.\.venv312\Scripts\Activate.ps1
python -m pip install -r requirements.txt


## running command
python -m streamlit run app.py