from dataclasses import dataclass
from langchain_community.vectorstores import FAISS
from rag.retrieval.retriever_base import RetrieverBase
from langchain_core.documents import Document

@dataclass
class RetrieverFAISS(RetrieverBase):
    index: FAISS
    
    def retrieve_documents(self, query: str, k: int= 5)  ->list[Document]:
        docs = self.index.similarity_search(query, k=k)
        return docs
    
    def retrieve_documents_with_scores(self, query: str, k: int= 5) -> tuple[list[Document], list[float]]:
        docs, scores = self.index.similarity_search_with_score(query, k=k)
        return docs, scores
    