import os
import json
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

class VectorStoreManager:
    def __init__(self, persist_directory="./chroma_db", model_name="sentence-transformers/all-mpnet-base-v2"):
        self.persist_directory = persist_directory
        self.embeddings = HuggingFaceEmbeddings(model_name=model_name)
        self.vector_db = None

    def load_vector_db(self):
        if os.path.exists(self.persist_directory):
            self.vector_db = Chroma(
                persist_directory=self.persist_directory, 
                embedding_function=self.embeddings
            )
        return self.vector_db

    def create_vector_db(self, json_path):
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Data file not found at {json_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        text = data.get("section_1024.17", "")
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = text_splitter.split_text(text)
        documents = [Document(page_content=chunk) for chunk in chunks]

        self.vector_db = Chroma.from_documents(
            documents, 
            self.embeddings, 
            persist_directory=self.persist_directory
        )
        return self.vector_db

    def get_retriever(self):
        if not self.vector_db:
            self.load_vector_db()
        return self.vector_db.as_retriever() if self.vector_db else None
