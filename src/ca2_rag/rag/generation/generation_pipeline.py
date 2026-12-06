from dataclasses import dataclass
from langchain.chat_models import BaseChatModel
from ca2_rag.rag.generation.generation_pipeline_base import GenerationPipelineBase
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.timed import timed
from ca2_rag.tracing import traced

@dataclass
class GenerationPipeline(GenerationPipelineBase):
    retriever: RetrieverBase
    model: BaseChatModel
        
    @traced("chain")
    @timed
    def invoke(self, query, k=10, model: BaseChatModel|None = None):    
        model = model if model else self.model
        retrieved_docs = self.retriever.retrieve_documents(query, k=k)
        retrieved_context= str.join("\n",[f"CHUNK #{index}: {doc.page_content}" for index, doc in enumerate(retrieved_docs)])
        augmented_prompt = f"""Given the filing context below answer the question.
        <QUESTION>
        {query}
        </QUESTION>    
        
        <FILING_CONTEXT>
        {retrieved_context}
        </FILING_CONTEXT>
        
        Important: 
        - Remember to answer only based on the context provided and not from any other source.
        - If the question cannot be answered based on the provided context, say that you don't know.
        """
            
        response = model.invoke(augmented_prompt)
        return response, retrieved_docs