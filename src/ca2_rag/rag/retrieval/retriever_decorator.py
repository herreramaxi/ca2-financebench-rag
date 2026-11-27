from dataclasses import dataclass
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from langchain_core.documents import Document

@dataclass
class RetrieverDecorator(RetrieverBase):
    decorated_retriever: RetrieverBase
    
    def retrieve_documents(self, query: str, k: int= 10) ->list[Document]:
        return self.decorated_retriever.retrieve_documents(query, k)
    
    def retrieve_documents_with_scores(self, query: str, k: int= 10) -> tuple[list[Document], list[float]]:
        return self.decorated_retriever.retrieve_documents_with_scores(query, k) 