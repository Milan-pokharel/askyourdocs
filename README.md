

# AskYourDocs
### Retrieval-Augmented Question Answering for Documents


AskYourDocs is a document-based Question Answering system that allows users to upload files (PDF, DOCX, TXT) and ask natural language questions.
The system uses Retrieval-Augmented Generation (RAG) to ensure answers are generated strictly from the uploaded document, minimizing hallucinations.



# Problem Statement

Large documents contain valuable information, but extracting specific answers manually is time-consuming.
Generic chatbots often hallucinate or provide responses not grounded in source material.

AskYourDocs solves this by answering questions only from the document content.



# Key Features

- Upload PDF, DOCX, or TXT files

- Semantic search using vector embeddings

- Accurate, context-aware answers via RAG

- Clean and fast Streamlit UI

- No document data is shared externally (except LLM inference)

- Modular and extendable architecture



# System Architecture
Document → Chunking → Embeddings → Vector Database → Retrieval → LLM Response



# Why AskYourDocs?

 Unlike generic chatbots, AskYourDocs:

 - Responds only using retrieved document context

 - Handles large documents efficiently

 - Demonstrates a clean and production-ready RAG pipeline

 - Is easy to extend for multi-document or enterprise use cases


# Use Cases

- Academic study materials

- Technical documentation

- Learning and experimenting with modern LLM workflows

- Internal knowledge assistants



# Tech Stack

- Python

- Streamlit

- LangChain

- ChromaDB

- Groq LLM

- PyPDF



# Installation & Setup

### Step 1: Clone the repository
```bash
git clone https://github.com/yourusername/askyourdocs.git
cd askyourdocs
```

### Step 2: Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3: Configure environment variables
```bash
cp .env.example .env
```

Add your LLM API key inside the `.env` file.

### Step 4: Run the application
```bash
streamlit run web_app.py
```



# Example Questions

What is this document about?

Explain the main concept in simple terms.

Summarize the key ideas.

What conclusions are presented in this document?



# Current Limitations

- Single document upload at a time

- Basic retrieval strategy



# Future Improvements

- Multi-document and folder-level support

- Advanced retrieval techniques (metadata filtering, reranking)

- Source citations for answers

- Improved UI and chat history

- Deployment as a web service



#  License

This project is intended for educational and experimental use.