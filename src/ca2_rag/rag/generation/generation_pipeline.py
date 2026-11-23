from dataclasses import dataclass
from langchain.chat_models import BaseChatModel
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase

@dataclass
class GenerationPipeline:
    retriever: RetrieverBase
    model: BaseChatModel
        
    def invoke(self, query, k=10):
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
            
        response = self.model.invoke(augmented_prompt)
        return response, retrieved_docs