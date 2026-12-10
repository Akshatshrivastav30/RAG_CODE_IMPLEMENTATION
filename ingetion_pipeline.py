import os
from langchain_community.document_loaders import TextLoader, DirectoryLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
load_dotenv()
def load_documents(docs_path="docs"):
    """load all the text file from the docs directory"""
    print(f"loading documents from {docs_path}.....")

    #check if the directory exist or not 
    if not os.path.exists(docs_path):
        raise FileNotFoundError(f"the directory {docs_path} dose not exist")
    #load all the files from docs directory
    loader=DirectoryLoader(
        path=docs_path,
        glob="*.txt",
        loader_cls=TextLoader
    )
    documents=loader.load()
   #print(f"number of documents loaded:{len(documents)}")
    if len(documents)==0:
        print("document folder is empty")
    for i, doc in enumerate(documents[:2]):#shows first two document info
        print(f"\nDocuments{i+1}:")
        print(f"source: {doc.metadata['source']}")
        print(f"content length: {len(doc.page_content)}")
        print(f"content preview:q {doc.page_content[:100]}....")
        print(f"metadata: {doc.metadata}")

    return documents
def split_documents(documents, chunk_size=800,chunk_overlap=0):
    """split documents into smaller chunks with overlap"""
    print("splitting documents into chunks....")
    text_splitter=CharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks=text_splitter.split_documents(documents)
    if chunks:
        for i, chunk in enumerate(chunks[:5]):
            print(f"\n ---chunk {i+1}")
            print(f" source: {chunk.metadata['source']}")
            print(f"length: {len(chunk.page_content)} charecters")
            print("content:")
            print(chunk.page_content)
            print("-" * 50)
        if len(chunks)>5:
            print(f"\n ... and {len(chunks)-5} more chunks")
    return chunks
def create_vector_store(chunks, persist_directory="db/chroma_db"):
    """create and persist ChromaDB vector store"""
    print("creating embeddings and storing in vector DB")
    embedding_model=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    #creating vector store
    vectorstore=Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_metadata={"hnsw:space":"cosine"}
    )
    print("finished creating vector store")
    print(f"vector store created and saved to:{persist_directory}")
    return vectorstore
def main():
    """Main ingestion pipeline"""
    print("=== RAG Document Ingestion Pipeline ===\n")
    
    # Define paths
    docs_path = "docs"
    persistent_directory = "db/chroma_db"
    
    # Check if vector store already exists
    if os.path.exists(persistent_directory):
        print("✅ Vector store already exists. No need to re-process documents.")
        
        embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = Chroma(
            persist_directory=persistent_directory,
            embedding_function=embedding_model, 
            collection_metadata={"hnsw:space": "cosine"}
        )
        print(f"Loaded existing vector store with {vectorstore._collection.count()} documents")
        return vectorstore
    
    print("Persistent directory does not exist. Initializing vector store...\n")
    
    # Step 1: Load documents
    documents = load_documents(docs_path)  

    # Step 2: Split into chunks
    chunks = split_documents(documents)
    
    # # Step 3: Create vector store
    vectorstore = create_vector_store(chunks, persistent_directory)
    
    print("\n✅ Ingestion complete! Your documents are now ready for RAG queries.")
    return vectorstore

if __name__ == "__main__":
    main()

