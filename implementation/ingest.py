import os
import re
import glob
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

from dotenv import load_dotenv

MODEL = "gpt-4.1-nano"

DB_NAME = str(Path(__file__).parent.parent / "vector_db")
KNOWLEDGE_BASE = str(Path(__file__).parent.parent / "knowledge-base")

load_dotenv(override=True)

embeddings = OpenAIEmbeddings(model="text-embedding-3-large")


def fetch_documents():
    print("Fetching documents from knowledge base...")
    folders = glob.glob(str(Path(KNOWLEDGE_BASE) / "*"))
    documents = []
    for folder in folders:
        doc_type = os.path.basename(folder)
        loader = DirectoryLoader(
            folder, glob="**/*.md", loader_cls=TextLoader, loader_kwargs={"encoding": "utf-8"}
        )
        folder_docs = loader.load()
        for doc in folder_docs:
            doc.metadata["doc_type"] = doc_type
            documents.append(doc)
    return documents

def parse_markdown_structure(text: str):
    lines = text.splitlines()

    doc_title = None
    section = None
    subsection = None
    item = None
    buffer = []

    output = []

    def flush():
        nonlocal buffer, item
        if not buffer:
            return

        content = "\n".join(buffer).strip()
        if not content:
            return

        obj = {
            "title": section or doc_title,
            "content": content
        }

        if subsection:
            obj["subsectionTitle"] = subsection

        if item:
            obj["itemTitle"] = item

        output.append(obj)

        buffer.clear()

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Document title
        if line.startswith("# "):
            doc_title = line[2:].strip()
            continue

        # Section
        if line.startswith("## "):
            flush()
            section = line[3:].strip()
            subsection = None
            item = None
            continue

        # Subsection
        if line.startswith("### "):
            flush()
            subsection = line[4:].strip()
            item = None
            continue

        # Job title
        job_match = re.match(r"\*\*(.*?)\*\*\s*-\s*(.*)", line)
        if job_match:
            flush()
            item = job_match.group(1) + " - " + job_match.group(2)
            continue

        buffer.append(line)

    flush()

    return output

def create_chunks(documents: list[Document]):
    print("Creating chunks from documents...")
    chunks: list[Document] = []
    for doc in documents:
        parsed = parse_markdown_structure(doc.page_content)
        for section in parsed:
            content = section["content"]
            file_name = Path(doc.metadata["source"]).stem

            text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
            split_chunks = text_splitter.split_text(content)
            for i, chunk in enumerate(split_chunks):
                chunks.append(Document(
                    page_content=f"Entity: {file_name}\nSection: {section.get('title')}\n" + (f"Subsection: {section.get('subsectionTitle')}\n" if section.get('subsectionTitle') else "") + (f"Item: {section.get('itemTitle')} - Part {i+1}\n" if section.get('itemTitle') else "") + f"\n{chunk}",
                    metadata={
                        "entity": file_name,
                        "source": doc.metadata["source"],
                        "doc_type": doc.metadata["doc_type"],
                        "sectionTitle": section.get("title"),
                        "subsectionTitle": section.get("subsectionTitle"),
                        "itemTitle": f"{section.get('itemTitle', '')} - Part {i+1}"
                    }
                ))

    return chunks


def create_embeddings(chunks):
    print("Creating embeddings and storing in vector database...")
    if os.path.exists(DB_NAME):
        Chroma(persist_directory=DB_NAME, embedding_function=embeddings).delete_collection()

    vectorstore = Chroma.from_documents(
        documents=chunks, embedding=embeddings, persist_directory=DB_NAME
    )

    collection = vectorstore._collection
    count = collection.count()

    sample_embedding = collection.get(limit=1, include=["embeddings"])["embeddings"][0]
    dimensions = len(sample_embedding)
    print(f"There are {count:,} vectors with {dimensions:,} dimensions in the vector store")
    return vectorstore


if __name__ == "__main__":
    documents = fetch_documents()
    chunks = create_chunks(documents)
    print(f"Created {len(chunks):,} chunks from {len(documents):,} documents")
    create_embeddings(chunks)
    print("Ingestion complete")
