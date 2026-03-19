import os
import glob
from pathlib import Path

import chromadb
from chromadb import EmbeddingFunction
from chromadb.config import Settings
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

CHUNK_SIZE = 5000
CHUNK_OVERLAP = 500
EMBEDDING_MODEL = "openai/text-embedding-3-small"
COLLECTION_NAME = "insurellm"
DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = str(Path(__file__).parent.parent / "knowledge-base")

load_dotenv(override=True)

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
    def __init__(self, lc_embeddings: OpenAIEmbeddings):
        self._embed = lc_embeddings

    def __call__(self, input: list[str]) -> list[list[float]]:
        return self._embed.embed_documents(input)


embedding_fn = ChromaEmbeddingAdapter(openai_embeddings)


def fetch_documents():
    """Load all markdown documents from the knowledge base."""
    folders = glob.glob(str(Path(KNOWLEDGE_BASE) / "*"))
    documents = []
    for folder in folders:
        doc_type = os.path.basename(folder)
        for file_path in Path(folder).glob("**/*.md"):
            content = file_path.read_text(encoding="utf-8")
            documents.append({
                "content": content,
                "source": str(file_path),
                "doc_type": doc_type,
            })
    print(f"Loaded {len(documents)} documents")
    return documents


def _extract_summary(content, max_chars=400):
    """Extract the opening section (up to second ## header) as a compact summary.

    This captures key identifying facts (name, title, salary, contract number,
    parties, dates) that appear at the top of every knowledge-base document.
    """
    lines = content.split("\n")
    summary_lines = []
    h2_count = 0
    for line in lines:
        if line.startswith("## "):
            h2_count += 1
            if h2_count >= 2:
                break
        summary_lines.append(line)

    summary = "\n".join(summary_lines).strip()
    if len(summary) > max_chars:
        truncated = summary[:max_chars]
        last_nl = truncated.rfind("\n")
        if last_nl > max_chars // 2:
            summary = truncated[:last_nl]
        else:
            summary = truncated
    return summary


def _split_text(text, chunk_size, chunk_overlap):
    """Split text into overlapping chunks, preferring natural break points."""
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        if end >= len(text):
            chunks.append(text[start:])
            break

        for sep in ["\n\n", "\n", ". ", " "]:
            bp = text.rfind(sep, start + chunk_size // 2, end)
            if bp != -1:
                end = bp + len(sep)
                break

        chunks.append(text[start:end])
        start = end - chunk_overlap

    return chunks


def create_chunks(documents):
    """Split documents into metadata-enriched chunks.

    Each chunk is prefixed with [doc_type], the document title, and a summary
    of the opening section. This ensures entity names and key facts (salary,
    contract number, pricing tier, etc.) appear in every chunk of a document,
    even when the document is too large to fit in a single chunk.
    """
    all_texts = []
    all_metadatas = []
    all_ids = []
    chunk_id = 0
    single_chunk_count = 0

    for doc in documents:
        source = doc["source"]
        doc_type = doc["doc_type"]
        title = Path(source).stem
        summary = _extract_summary(doc["content"])

        prefix = f"[{doc_type}] {title}\n{summary}\n---\n"
        effective_size = max(CHUNK_SIZE - len(prefix), 500)

        pieces = _split_text(doc["content"], effective_size, CHUNK_OVERLAP)
        if len(pieces) == 1:
            single_chunk_count += 1

        for idx, piece in enumerate(pieces):
            all_texts.append(prefix + piece)
            all_metadatas.append({
                "source": source,
                "doc_type": doc_type,
                "chunk_index": idx,
            })
            all_ids.append(str(chunk_id))
            chunk_id += 1

    print(f"Created {len(all_texts)} chunks from {len(documents)} documents "
          f"({single_chunk_count} docs fit in a single chunk)")
    return all_texts, all_metadatas, all_ids


def create_embeddings(texts, metadatas, ids):
    """Build a Chroma vector store from chunks."""
    client = chromadb.PersistentClient(
        path=DB_NAME,
        settings=Settings(anonymized_telemetry=False),
    )

    try:
        client.delete_collection(COLLECTION_NAME)
        print("Deleted existing collection")
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
    )

    batch_size = 50
    total_batches = -(-len(texts) // batch_size)

    for i in range(0, len(texts), batch_size):
        batch_num = i // batch_size + 1
        end = min(i + batch_size, len(texts))
        print(f"Embedding batch {batch_num}/{total_batches} ({end - i} chunks)")
        collection.add(
            documents=texts[i:end],
            metadatas=metadatas[i:end],
            ids=ids[i:end],
        )

    count = collection.count()
    sample = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
    print(f"Stored {count:,} vectors with {len(sample):,} dimensions")
    return collection


if __name__ == "__main__":
    documents = fetch_documents()
    texts, metadatas, ids = create_chunks(documents)
    create_embeddings(texts, metadatas, ids)
    print("Ingestion complete")
