import os
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder
from app.config import PINECONE_API_KEY, INDEX_NAME, PINECONE_REGION

pc = Pinecone(api_key=PINECONE_API_KEY)

# ✅ Check if index exists
if INDEX_NAME not in [i.name for i in pc.list_indexes()]:
    print("⚠️ Index not found. Creating new index...")

    pc.create_index(
        name=INDEX_NAME,
        dimension=384,  # MiniLM embedding size
        metric="dotproduct",
        spec=ServerlessSpec(
            cloud="aws",
            region=PINECONE_REGION
        )
    )

index = pc.Index(INDEX_NAME)

bm25 = BM25Encoder()
if os.path.exists("bm25_model.json"):
    bm25.load("bm25_model.json")


def weight_by_alpha(sparse, dense, alpha):
    return {
        "indices": sparse["indices"],
        "values": [float(v) * (1 - alpha) for v in sparse["values"]],
    }, [float(v) * alpha for v in dense]


def hybrid_query(query_sparse, query_dense, alpha=0.4, top_k=10):
    sparse, dense = weight_by_alpha(query_sparse, query_dense, alpha)

    return index.query(
        vector=dense,
        sparse_vector=sparse,
        top_k=top_k,
        include_metadata=True
    )
