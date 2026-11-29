
from dataclasses import dataclass

from langchain.chat_models import BaseChatModel
from ca2_rag.rag.generation.generation_pipeline_base import GenerationPipelineBase

@dataclass
class EvalConfig():
    k_results: int
    prefix: str
    generation_pipeline: GenerationPipelineBase
    
    def get_prefix(self):
        return f"{self.prefix}-{self.k_results}K"      
    

@dataclass
class EvalConfigModel():
    model_name:str