from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L12-v2')

def produce_embeddings(chunks):
    return [model.encode(c) for c in chunks]
