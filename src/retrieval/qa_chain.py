
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from typing import Any

from dotenv import load_dotenv
load_dotenv()


#Prompt 
def get_prompt() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_template("""
You are an expert AI assistant. Use ONLY the provided context to answer the user's question.

Rules:
1. Provide a clear, concise, and complete answer.
2. Combine multiple relevant parts of the context if necessary.
3. Do NOT invent information or provide answers not supported by the context.
4. If the answer cannot be found in the context, respond exactly:
    "The pdf does not provide information on this topic."
5. Do NOT include page numbers, document IDs, or metadata.
6. Write in full sentences with a professional tone.
7. For processes, steps, strategies, challenges, or recommendations,
    present the answer as bullet points starting with a dash (-).
8. This chain is ONLY for question-answering. Do NOT attempt chapter or document summaries.

Context:
{context}

Question:
{question}

Answer:
""".strip())


#SUMMARY PIPELINE:
def summarize_by_metadata(vectordb, chapter: str | None = None) -> str:
    if chapter:
        result = vectordb.get(where={"chapter": chapter})
    else:
        result = vectordb.get()

    documents = result.get("documents", [])

    full_text = " ".join(documents)
    if len(full_text) < 1500:
        return (
            "I cannot generate a reliable summary because the "
            "required chapter content is incomplete."
        )

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.1
    )

    partial_summaries = []
    for chunk in documents:
        partial_summaries.append(
            llm.invoke(
                f"Summarize the key ideas faithfully:\n{chunk}"
            ).content
        )

    final_summary = llm.invoke(
        "Combine the following into a clear, structured summary:\n"
        + "\n".join(partial_summaries)
    )

    return final_summary.content

def create_rag_chain(vectordb: Any) -> Any:
    retriever = vectordb.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 6, "fetch_k": 15}
    )

    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.1
    )

    chain = (
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        | get_prompt()
        | llm
        | StrOutputParser()
    )

    return chain

