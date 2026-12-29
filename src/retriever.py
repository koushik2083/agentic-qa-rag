import math
import re
import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings


VOCAB = [
    "etl", "price", "prices", "null", "quarantine", "slack", "staging",
    "playwright", "flaky", "retry", "retries", "ci", "github", "actions",
    "sql", "3nf", "normalization", "table", "tables", "foreign", "key",
]


class SimpleKeywordEmbedding(EmbeddingFunction[Documents]):
    def __call__(self, input: Documents) -> Embeddings:
        vectors = []
        for text in input:
            tokens = re.findall(r"[a-z0-9]+", text.lower())
            vec = [float(tokens.count(word)) for word in VOCAB]
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


SAMPLE_DOCS = [
    {
        "id": "doc-etl-null",
        "text": "If price_audit ETL flags NULL prices, quarantine the row in staging_errors and alert Slack.",
        "source": "etl_runbook.md",
    },
    {
        "id": "doc-ci-retry",
        "text": "Flaky Playwright tests must use 2 automatic retries in GitHub Actions before failing the build.",
        "source": "qa_policy.md",
    },
    {
    "id": "doc-sql-3nf",
    "text": "All SQL transactional tables must follow 3NF normalization with foreign key constraints and NOT NULL checks.",
    "source": "db_standards.md",
    },
]


def build_collection(name: str = "qa_knowledge_base"):
    client = chromadb.Client()
    collection = client.get_or_create_collection(
        name=name,
        embedding_function=SimpleKeywordEmbedding(),
    )
    collection.upsert(
        ids=[d["id"] for d in SAMPLE_DOCS],
        documents=[d["text"] for d in SAMPLE_DOCS],
        metadatas=[{"source": d["source"]} for d in SAMPLE_DOCS],
    )
    return collection


def retrieve_top_doc(collection, query: str, n_results: int = 1) -> dict:
    results = collection.query(query_texts=[query], n_results=n_results)
    return {
        "document": results["documents"][0][0],
        "source": results["metadatas"][0][0]["source"],
        "distance": float(results["distances"][0][0]),
    }