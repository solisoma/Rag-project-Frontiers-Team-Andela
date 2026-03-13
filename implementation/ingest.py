from pathlib import Path
from litellm import completion
from tqdm import tqdm
from chromadb import PersistentClient
from openai import OpenAI
from multiprocessing import Pool
from tenacity import retry, wait_exponential
from dotenv import load_dotenv

from implementation.schema import Chunks

load_dotenv(override=True)
openai = OpenAI()

MODEL = "gpt-4.1-nano"
DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = str(Path(__file__).parent.parent / "knowledge-base")
AVERAGE_CHUNK_SIZE = 1000
WORKERS = 5

collection_name = "docs"
embedding_model = "text-embedding-3-large"
wait = wait_exponential(multiplier=1, min=10, max=240)


def prepare_chunk_prompt(document):
    how_many = (len(document["text"]) // AVERAGE_CHUNK_SIZE) + 1

    return f"""
You are an expert document processor preparing content for a Retrieval-Augmented Generation (RAG) knowledge base.

Your task is to split the document into multiple **overlapping chunks** that will later be used by a chatbot to answer questions about the company **Insurellm**.

DOCUMENT METADATA
Document type: {document["type"]}
Document source: {document["source"]}

CHUNKING GUIDELINES
- Split the document into approximately {how_many} chunks.
- Each chunk should contain a **continuous portion of the document**.
- Ensure **no part of the document is omitted**.
- Chunks should **overlap by about 20–30% of their content** (approximately 50 words) to improve retrieval accuracy.
- Avoid splitting sentences in unnatural places when possible.
- Maintain the original wording of the document text.

FOR EACH CHUNK PROVIDE
1. headline — a short descriptive title for the chunk
2. summary — a concise 1–2 sentence description of the chunk's content
3. text — the exact text of the chunk from the document

IMPORTANT RULES
- The combined chunks must cover the **entire document**.
- Do not invent or modify text.
- Preserve the original wording inside the "text" field.
- Ensure overlapping sections appear in adjacent chunks.

DOCUMENT TO PROCESS

{document["text"]}

Generate the chunks now.
"""


def fetch_documents():
    """Loads documents from the knowledge base"""

    documents = []

    for folder in Path(KNOWLEDGE_BASE).iterdir():
        doc_type = folder.name
        for file in folder.rglob("*.md"):
            with open(file, "r", encoding="utf-8") as f:
                documents.append({"type": doc_type, "source": file.as_posix(), "text": f.read()})

    print(f"Loaded {len(documents)} documents")
    return documents

def prepare_chunk_messages(document):
    return [
        {"role": "user", "content": prepare_chunk_prompt(document)},
    ]

@retry(wait=wait)
def process_document(document):
    messages = prepare_chunk_messages(document)
    response = completion(model=MODEL, messages=messages, response_format=Chunks)
    reply = response.choices[0].message.content
    doc_as_chunks = Chunks.model_validate_json(reply).chunks
    return [chunk.as_result(document) for chunk in doc_as_chunks]
    

def create_chunks(documents):
    chunks = []
    with Pool(processes=WORKERS) as pool:
        for result in tqdm(pool.imap_unordered(process_document, documents), total=len(documents)):
            chunks.extend(result)
    return chunks


def create_embeddings(chunks):
    chroma = PersistentClient(path=DB_NAME)
    if collection_name in [c.name for c in chroma.list_collections()]:
        chroma.delete_collection(collection_name)

    texts = [chunk.page_content for chunk in chunks]
    emb = openai.embeddings.create(model=embedding_model, input=texts).data
    vectors = [e.embedding for e in emb]

    collection = chroma.get_or_create_collection(collection_name)

    ids = [str(i) for i in range(len(chunks))]
    metas = [chunk.metadata for chunk in chunks]

    collection.add(ids=ids, embeddings=vectors, documents=texts, metadatas=metas)
    print(f"Vectorstore created with {collection.count()} documents")

if __name__ == "__main__":
    documents = fetch_documents()
    chunks = create_chunks(documents)
    create_embeddings(chunks)
    print("Ingestion complete")
