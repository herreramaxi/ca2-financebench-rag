from dataclasses import dataclass
from langchain_community.retrievers import BM25Retriever
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase

@dataclass
class RetrieverBM25(RetrieverBase):
    bm25_retriever :BM25Retriever
    
    def retrieve_documents(self, query, k = 10):
        documents = self.bm25_retriever.invoke(query)[:k] or []
        return documents

    def retrieve_documents_with_scores(self, query, k = 10):
        raise NotImplementedError

    