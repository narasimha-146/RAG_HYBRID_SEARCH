import os
from app.rag import run_rag
from app.retriever import hybrid_query, bm25, index
from app.embeddings import produce_embeddings
from app.ingest import ingest


def is_index_empty():
    stats = index.describe_index_stats()
    count = stats.total_vector_count if hasattr(stats, "total_vector_count") else stats.get("total_vector_count", 0)
    return count == 0


def query_pipeline(query):
    sparse = bm25.encode_queries(query)
    dense = produce_embeddings([query])[0]

    return hybrid_query(sparse, dense, alpha=0.4, top_k=10)


def initialize_system():
    if is_index_empty() or not os.path.exists("bm25_model.json"):
        print("Initialization required (index empty or BM25 model missing). Running ingestion...")
        ingest()


def ask(query):
    context, answer = run_rag(query, query_pipeline)
    return context, answer