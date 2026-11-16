from dataclasses import dataclass
from langchain_community.vectorstores import FAISS
from RAG.retrieval.retriever_base import RetrieverBase

@dataclass
class RetrieverFAISS(RetrieverBase):
    index: FAISS
    
    def retrieve_documents(self, query: str, k: int= 5):
        docs = self.index.similarity_search(query, k=k)
        return docs
    