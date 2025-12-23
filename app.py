
import os
from src.utils.file_utils import clear_previous_data
from src.ingestion.ingest import ingest_pdf
from src.retrieval.qa_chain import create_rag_chain
from src.config import UPLOAD_DIR


from dotenv import load_dotenv
load_dotenv()

def main():
    """
    Main function to run the Ask My Book (RAG) CLI application.
    - Uploads a PDF
    - Ingests and splits it into chunks
    - Builds vector store
    - Allows user to ask questions interactively
    """
    print("📘 Welcome to Ask My Book (RAG)")

    # Ask user for PDF:
    pdf_path = input("Enter path to your PDF book: ").strip()

    if not os.path.exists(pdf_path):
        print("❌ File not found")
        return

    if not pdf_path.lower().endswith(".pdf"):
        print("❌ Please provide a valid PDF file")
        return

    # Clear previous files and vector DB:
    clear_previous_data()

    # Save uploaded PDF:
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    saved_path = os.path.join(UPLOAD_DIR, os.path.basename(pdf_path))
    with open(pdf_path, "rb") as src_file, open(saved_path, "wb") as dst_file:
        dst_file.write(src_file.read())

    print("⏳ Ingesting book...")
    try:
        ingest_pdf(saved_path)
    except Exception as e:
        print(f"❌ Error during ingestion: {e}")
        return

    # Create RAG chain AFTER ingestion:
    try:
        rag_chain = create_rag_chain()
    except Exception as e:
        print(f"❌ Error creating RAG chain: {e}")
        return

    print("✅ Book ready! Ask questions.\n")

    # Q&A loop
    while True:
        query = input("Ask (or type 'exit'): ").strip()
        if query.lower() == "exit":
            break

        try:
            answer = rag_chain.invoke(query)
        except Exception as e:
            print(f"❌ Error generating answer: {e}")
            continue

        print("\n📖 Answer:\n", answer, "\n")


if __name__ == "__main__":
    main()
