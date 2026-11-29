from abc import ABC, abstractmethod

from langchain.chat_models import BaseChatModel

class GenerationPipelineBase(ABC):
    @abstractmethod
    def invoke(self, query, k=10, model: BaseChatModel|None = None):    
        pass
    