from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_text(doc, chunk_size=800, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.create_documents([doc])
