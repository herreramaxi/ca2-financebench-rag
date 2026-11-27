from dataclasses import dataclass
from langchain.chat_models import BaseChatModel
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase

@dataclass
class GenerationPipelinePromptOptimized:
    retriever: RetrieverBase
    model: BaseChatModel
        
    def invoke(self, query, k=10):
        retrieved_docs = self.retriever.retrieve_documents(query = query, k=k)
        retrieved_context= str.join("\n",[ f"""CHUNK #{index}
                                          {doc.metadata['prefix']}
                                          {doc.metadata['original_content']}"""
                                          for index, doc in enumerate(retrieved_docs)])
        
        augmented_prompt = f"""You have been tasked with helping us to answer the following query:
<query>
{query}
</query>

You have access to the following documents which are meant to provide context as you answer the query:
<documents>
{retrieved_context}
</documents>

**Important:**
- Please remain faithful to the underlying context, and only deviate from it if you are 100% sure that you know the answer already.
- If the question cannot be answered based on the provided context, say that you don't know.
- Answer the question now, and avoid providing preamble such as 'Here is the answer', etc."""      

        response = self.model.invoke(augmented_prompt)
        return response, retrieved_docs