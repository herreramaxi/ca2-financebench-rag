from dataclasses import dataclass
from langchain_community.retrievers import BM25Retriever
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.tracing import traced

@dataclass
class RetrieverBM25(RetrieverBase):
    bm25_retriever :BM25Retriever

    @traced("retriever")
    def retrieve_documents(self, query, k = 10):
        retriever = self.bm25_retriever.model_copy(update={"k": k})
        documents = retriever.invoke(query) or []
        return documents

    def retrieve_documents_with_scores(self, query, k = 10):
        raise NotImplementedError

    