from abc import abstractmethod

class RetrieverBase:           
    @abstractmethod
    def retrieve_documents(self, query: str, k: int= 5):
        pass
        