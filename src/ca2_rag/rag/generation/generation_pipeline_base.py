from abc import ABC, abstractmethod

class GenerationPipelineBase(ABC):
    @abstractmethod
    def invoke(self, query, k=10):    
        pass
    