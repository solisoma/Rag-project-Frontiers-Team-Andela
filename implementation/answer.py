import time
import random
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from dotenv import load_dotenv


load_dotenv(override=True)

MODEL = "gpt-4.1-mini"
DB_NAME = str(Path(__file__).parent.parent / "vector_db")

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
RETRIEVAL_K = 20


SYSTEM_PROMPT = """You are an expert assistant for Insurellm, an insurance technology company.
Answer the user's question using ONLY the context provided below. Be precise and specific:
- Include exact names, numbers, dates, and dollar amounts from the context.
- If the question asks for a specific fact, state it directly without unnecessary preamble.
- If the context contains the answer across multiple passages, synthesize all relevant information.
- If you cannot find the answer in the context, say "I don't have that information."

Context:
{context}
"""

vectorstore = Chroma(persist_directory=DB_NAME, embedding_function=embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
llm = ChatOpenAI(temperature=0, model_name=MODEL, max_retries=10)


def fetch_context(question: str) -> list[Document]:
    """
    Retrieve relevant context documents using multi-query retrieval and cross-encoder re-ranking.
    """
    sub_queries = _generate_sub_queries(question)

    all_docs = []
    seen = set()
    for query in sub_queries:
        docs = retriever.invoke(query)
        for doc in docs:
            doc_id = doc.page_content[:200]
            if doc_id not in seen:
                seen.add(doc_id)
                all_docs.append(doc)

    if not all_docs:
        return []

    pairs = [(question, doc.page_content) for doc in all_docs]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(scores, all_docs), key=lambda x: x[0], reverse=True)
    return [doc for _, doc in ranked][:RETRIEVAL_K]


def _generate_sub_queries(question: str) -> list[str]:
    """Break a question into sub-queries for better multi-document retrieval."""
    try:
        decompose_prompt = (
            "Break this question into 2-3 simpler search queries that would help "
            "find the answer in a company knowledge base. Return one query per line, nothing else.\n\n"
            f"Question: {question}"
        )
        response = _invoke_with_retry(
            [HumanMessage(content=decompose_prompt)]
        )
        sub_queries = [q.strip() for q in response.strip().split("\n") if q.strip()]
        sub_queries.append(question)
        return sub_queries
    except Exception:
        return [question]


def _invoke_with_retry(messages, max_attempts=15):
    """Call the LLM with retry logic for rate limits."""
    for attempt in range(max_attempts):
        try:
            response = llm.invoke(messages)
            return response.content
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e).lower():
                wait = (2 ** attempt * 0.5) + random.uniform(0, 1)
                time.sleep(min(wait, 30))
            else:
                raise
    return llm.invoke(messages).content


def answer_question(question: str, history: list[dict] = []) -> tuple[str, list[Document]]:
    """
    Answer the given question with RAG; return the answer and the context documents.
    """
    docs = fetch_context(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    if len(context) > 5000:
        context = context[:5000]
    system_prompt = SYSTEM_PROMPT.format(context=context)
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question))
    response = _invoke_with_retry(messages)
    return response, docs
