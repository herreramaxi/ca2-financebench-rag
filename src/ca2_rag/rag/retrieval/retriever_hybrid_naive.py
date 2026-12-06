from dataclasses import dataclass
from langchain_community.retrievers import BM25Retriever
from langchain_community.vectorstores import FAISS
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.rag.retrieval.retriever_decorator import RetrieverDecorator
from ca2_rag.rag.retrieval.retriever_faiss import RetrieverFAISS
from ca2_rag.tracing import traced
from langchain_core.documents import Document

# @dataclass
# class RetrieverHybridNaive(RetrieverFAISS):
#     index: FAISS
#     bm25_retriever :BM25Retriever
    
    # def retrieve_documents(self, query: str, k: int= 10)->list[Document]:     
    #     dense_results = super().retrieve_documents(query, k)
    #     sparse_results= self.bm25_retriever.invoke(query)[:k] or []
    #     documents = dense_results + sparse_results
        
    #     return documents        
            
    # def retrieve_documents_with_scores(self, query: str, k: int= 10) -> tuple[list[Document], list[float]]:
    #     dense_results, scores = super().retrieve_documents_with_scores(query, k=k)
    #     sparse_results = self.bm25_retriever.invoke(query)[:k] or []
    #     documents = dense_results + sparse_results

    #     # BM25 returns documents without scores, so use placeholders to keep
    #     # the scores aligned with the combined document list.
    #     combined_scores = scores + [0.0] * len(sparse_results)
    #     return documents, combined_scores

@dataclass        
class RetrieverHybridNaive(RetrieverBase):
    dense_retriever: RetrieverBase
    sparse_retriever: RetrieverBase 

    @traced("retriever")
    def retrieve_documents(self, query: str, k: int= 10)->list[Document]:
        print("RetrieverHybridNaive: retrieve_documents")
        dense_results = self.dense_retriever.retrieve_documents(query, k)
        sparse_results= self.sparse_retriever.retrieve_documents(query, k)
        return self._deduplicate(dense_results + sparse_results)[:k]

    def _deduplicate(self, documents: list[Document]) -> list[Document]:
        unique: list[Document] = []
        seen: set[str] = set()
        for doc in documents:
            key = doc.page_content
            if key in seen:
                continue
            seen.add(key)
            unique.append(doc)
        return unique

    def retrieve_documents_with_scores(self, query, k = 10):
        raise NotImplementedError
