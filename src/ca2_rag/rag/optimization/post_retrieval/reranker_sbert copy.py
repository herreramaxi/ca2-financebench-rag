from dataclasses import dataclass
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from ca2_rag.rag.retrieval.retriever_decorator import RetrieverDecorator

#https://huggingface.co/blog/ettin-reranker
#https://sbert.net/
#https://huggingface.co/cross-encoder/models
#https://www.mongodb.com/resources/basics/artificial-intelligence/reranking-models
@dataclass
class ReRankerSBERT(RetrieverDecorator):
    cross_encoder_model :str = "cross-encoder/ettin-reranker-68m-v1"
    reranker: CrossEncoder | None = None
    def __post_init__(self):
        print("__post_init__")
        self.reranker = CrossEncoder(self.cross_encoder_model)
        print(f"{None if self.reranker is None else type(self.reranker)}")
        
    def retrieve_documents(self, query: str, k: int= 5)->list[Document]:
        print("ReRankerSBERT: retrieve_documents")
        retrieved_docs = self.decorated_retriever.retrieve_documents(query, 100)
        passages = [doc.page_content for doc in retrieved_docs]
        ranked = self.reranker.rank(query, passages, top_k=k, return_documents=True)
        return [retrieved_docs[item["corpus_id"]] for item in ranked]
