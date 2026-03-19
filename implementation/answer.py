import os
from pathlib import Path

import chromadb
from chromadb import EmbeddingFunction
from chromadb.config import Settings
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv(override=True)

ANSWER_MODEL = "openai/gpt-4.1-mini"
EMBEDDING_MODEL = "openai/text-embedding-3-small"
COLLECTION_NAME = "insurellm"
DB_NAME = str(Path(__file__).parent.parent / "vector_db")
RETRIEVAL_K = 25

openrouter_api_key = os.getenv("OPENROUTER_API_KEY")
if not openrouter_api_key:
    raise ValueError("OPENROUTER_API_KEY is not set. Add it to your .env file.")

openai_embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=openrouter_api_key,
    base_url="https://openrouter.ai/api/v1",
    check_embedding_ctx_length=False,
)


class ChromaEmbeddingAdapter(EmbeddingFunction):
    """Adapts LangChain OpenAIEmbeddings to chromadb's EmbeddingFunction."""

    def __init__(self, lc_embeddings: OpenAIEmbeddings):
        self._embed = lc_embeddings

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._embed.embed_documents(input)


embedding_fn = ChromaEmbeddingAdapter(openai_embeddings)

_client = chromadb.PersistentClient(
    path=DB_NAME,
    settings=Settings(anonymized_telemetry=False),
)
_collection = _client.get_or_create_collection(
    name=COLLECTION_NAME,
    embedding_function=embedding_fn,
)

llm = ChatOpenAI(
    temperature=0,
    model=ANSWER_MODEL,
    api_key=openrouter_api_key,
    base_url="https://openrouter.ai/api/v1",
)

SYSTEM_PROMPT = """You are an expert assistant for Insurellm, an insurance technology company.
Answer the user's question accurately and completely using ONLY the provided context.
Be specific: include exact names, numbers, dates, dollar amounts, and percentages from the context.
Be thorough: address every aspect of the question.
If the context doesn't contain enough information to fully answer, say so clearly.

Context:
{context}"""


def fetch_context(question: str) -> list[Document]:
    """Retrieve relevant context documents for a question."""
    results = _collection.query(
        query_texts=[question],
        n_results=RETRIEVAL_K,
        include=["documents", "metadatas"],
    )
    docs = []
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        docs.append(Document(page_content=text, metadata=meta))
    return docs


def answer_question(question: str, history: list[dict] = []) -> tuple[str, list[Document]]:
    """Answer the given question with RAG; return the answer and the context documents."""
    docs = fetch_context(question)
    context = "\n\n".join(doc.page_content for doc in docs)
    system_prompt = SYSTEM_PROMPT.format(context=context)
    messages = [SystemMessage(content=system_prompt)]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=question))
    response = llm.invoke(messages)
    return response.content, docs
