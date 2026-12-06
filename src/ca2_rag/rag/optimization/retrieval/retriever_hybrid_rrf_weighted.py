from dataclasses import dataclass
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.tracing import traced

#ref: https://platform.claude.com/cookbook/capabilities-contextual-embeddings-guide
#ref: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
@dataclass
class RetrieverHybridRRFWeighted(RetrieverBase):
    """"Retriever Reciprocal Ranking Fusion (RRF) with weights (0.8 dense retrieval and 0.2 sparse retieval)"""
    dense_retriever: RetrieverBase
    sparse_retriever: RetrieverBase   
    num_chunks_to_recall : int = 150
    k_rrf_constant:int = 60
    dense_weight: int = 0.8
    sparse_weight: int = 0.2
    
    @traced("retriever")
    def retrieve_documents(self, query, k = 10):
        dense_documents = self.dense_retriever.retrieve_documents(query, self.num_chunks_to_recall)
        sparse_documents = self.sparse_retriever.retrieve_documents(query, self.num_chunks_to_recall)                
        ducuments_by_key = {}
        scores_by_key = {}
        
        for rank, doc in enumerate(dense_documents, start=1):
            key = (doc.metadata["source"], doc.metadata["page"], doc.page_content)
            ducuments_by_key[key] = doc
            scores_by_key[key]=   scores_by_key.get(key, 0) + self.dense_weight / (self.k_rrf_constant + rank)
    
        for rank, doc in enumerate(sparse_documents, start=1):
            key = (doc.metadata["source"], doc.metadata["page"], doc.page_content)
            ducuments_by_key[key] = doc
            scores_by_key[key]=   scores_by_key.get(key, 0) + self.sparse_weight / (self.k_rrf_constant + rank)                
                        
        ranked = sorted(scores_by_key, 
                        key = scores_by_key.get, 
                        reverse=True #Descendig: higher the socre the better
                        )        
        return [ducuments_by_key[key] for key in ranked][:k] 
        
    def retrieve_documents_with_scores(self, query, k = 10):
        raise NotImplementedError

    