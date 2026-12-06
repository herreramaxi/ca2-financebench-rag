from dataclasses import dataclass
from langchain_community.vectorstores import FAISS
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.tracing import traced
from langchain_core.documents import Document

@dataclass
class RetrieverFAISS(RetrieverBase):
    index: FAISS

    @traced("retriever")
    def retrieve_documents(self, query: str, k: int= 10)  ->list[Document]:
        print("RetrieverFAISS: retrieve_documents")
        docs = self.index.similarity_search(query, k=k)
        return docs

    @traced("retriever")
    def retrieve_documents_with_scores(self, query: str, k: int= 10) -> tuple[list[Document], list[float]]:
        pairs = self.index.similarity_search_with_score(query, k=k)
        docs = [doc for doc, _score in pairs]
        scores = [float(score) for _doc, score in pairs]
        return docs, scores
    