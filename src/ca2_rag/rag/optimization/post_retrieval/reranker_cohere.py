from dataclasses import dataclass
from dotenv import load_dotenv
from openrouter import OpenRouter
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.tracing import traced
from langchain_core.documents import Document
import os

#https://platform.claude.com/cookbook/capabilities-contextual-embeddings-guide
@dataclass
class ReRankerCohere(RetrieverBase):
    retriever: RetrieverBase
    model :str = "cohere/rerank-5-pro"
    client : OpenRouter | None = None
    
    def __post_init__(self):
        load_dotenv()
        self.client = OpenRouter(api_key = os.environ["OPENROUTER_API_KEY"])
            
    @traced("retriever")
    def retrieve_documents(self, query: str, k: int= 10)->list[Document]:        
        print("ReRankerCohere: retrieve_documents")
        retrieved_docs = self.retriever.retrieve_documents(query, k * 10)
        passages = [doc.page_content for doc in retrieved_docs]
        response = self.client.rerank.rerank(
            model= self.model,
            query=query,
            documents=passages,
            top_n=min(k, len(passages)),
            )
        
        return [retrieved_docs[result.index] for result in response.results]

    def retrieve_documents_with_scores(self, query, k = 10):
        raise NotImplementedError
