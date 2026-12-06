from dataclasses import dataclass
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.tracing import traced

#https://huggingface.co/blog/ettin-reranker
#https://sbert.net/
#https://huggingface.co/cross-encoder/models
@dataclass
class ReRankerSBERT(RetrieverBase):
    retriever: RetrieverBase
    cross_encoder_model :str = "cross-encoder/ettin-reranker-68m-v1"
    reranker: CrossEncoder | None = None
    
    def __post_init__(self):
        print("__post_init__")
        self.reranker = CrossEncoder(self.cross_encoder_model)
        print(f"{None if self.reranker is None else type(self.reranker)}")
        
    @traced("retriever")
    def retrieve_documents(self, query: str, k: int= 10)->list[Document]:
        print("ReRankerSBERT: retrieve_documents")
        #retrieve 10 times the k value: https://platform.claude.com/cookbook/capabilities-contextual-embeddings-guide
        retrieved_docs = self.retriever.retrieve_documents(query, k * 10) 
        passages = [doc.page_content for doc in retrieved_docs]
        ranked = self.reranker.rank(query, passages, top_k=k, return_documents=True)
        return [retrieved_docs[item["corpus_id"]] for item in ranked]

    def retrieve_documents_with_scores(self, query, k = 10):
        raise NotImplementedError

