from dataclasses import dataclass
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from rag.retrieval.retriever_base import RetrieverBase
from rag.retrieval.retriever_faiss import RetrieverFAISS
from langchain_core.documents import Document

@dataclass
class RetrieverHybridFAISS(RetrieverFAISS):
    index: FAISS
    bm25_retriever :BM25Retriever
    
    def retrieve_documents(self, query: str, k: int= 5)->list[Document]:     
        dense_results = super().retrieve_documents(query, k)
        sparse_results= self.bm25_retriever.invoke(query)[:k] or []
        documents = dense_results + sparse_results
        
        return documents        
            
    def retrieve_documents_with_scores(self, query: str, k: int= 5) -> tuple[list[Document], list[float]]:
        dense_results, scores = super().retrieve_documents_with_scores(query, k=k)
        sparse_results = self.bm25_retriever.invoke(query)[:k] or []
        documents = dense_results + sparse_results

        # BM25 returns documents without scores, so use placeholders to keep
        # the scores aligned with the combined document list.
        combined_scores = scores + [0.0] * len(sparse_results)
        return documents, combined_scores
        