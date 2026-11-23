from dataclasses import dataclass
from dotenv import load_dotenv
from openrouter import OpenRouter
from ca2_rag.rag.retrieval.retriever_decorator import RetrieverDecorator
from langchain_core.documents import Document
import os

@dataclass
class ReRankerCohere(RetrieverDecorator):
    model :str = "cohere/rerank-5-pro"
    reranker_candidates: int = 100
    client : OpenRouter | None = None
    
    def __post_init__(self):
        load_dotenv()
        self.client = OpenRouter(api_key = os.environ["OPENROUTER_API_KEY"])
            
    def retrieve_documents(self, query: str, k: int= 5)->list[Document]:        
        print("ReRankerCohere: retrieve_documents")
        retrieved_docs = self.decorated_retriever.retrieve_documents(query, self.reranker_candidates)
        passages = [doc.page_content for doc in retrieved_docs]
        response = self.client.rerank.rerank(
            model= self.model,
            query=query,
            documents=passages,
            top_n=min(k, len(passages)),
            )
        
        return [retrieved_docs[result.index] for result in response.results]