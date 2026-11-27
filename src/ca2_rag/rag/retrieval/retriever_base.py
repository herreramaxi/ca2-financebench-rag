from abc import ABC, abstractmethod
from langchain_core.documents import Document

class RetrieverBase(ABC):           
    @abstractmethod
    def retrieve_documents(self, query: str, k: int= 10) ->list[Document]:
        pass
    
    @abstractmethod        
    def retrieve_documents_with_scores(self, query: str, k: int= 10) -> tuple[list[Document], list[float]]:
        pass