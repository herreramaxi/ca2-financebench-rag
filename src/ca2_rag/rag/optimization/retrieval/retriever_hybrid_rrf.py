from dataclasses import dataclass
from ca2_rag.rag.retrieval.retriever_base import RetrieverBase
from ca2_rag.tracing import traced

@dataclass
class RetrieverHybridRRF(RetrieverBase):
    """"Retriever Reciprocal Ranking Fusion (RRF)"""
    dense_retriever: RetrieverBase
    sparse_retriever: RetrieverBase 
    #ref: https://platform.claude.com/cookbook/capabilities-contextual-embeddings-guide   
    num_chunks_to_recall : int = 150
    #ref: https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
    k_rrf_constant:int = 60
    
    #ref: https://docs.langchain.com/oss/python/langchain/retrieval-optimization
    #ref: https://machinelearningmastery.com/implementing-hybrid-semantic-lexical-search-in-rag/
    @traced("retriever")
    def retrieve_documents(self, query, k = 10):
        dense_documents = self.dense_retriever.retrieve_documents(query, self.num_chunks_to_recall)
        sparse_documents = self.sparse_retriever.retrieve_documents(query, self.num_chunks_to_recall)
        # documents = dense_documents + sparse_documents
                
        ducuments_by_key = {}
        scores_by_key = {}
        for documents in (dense_documents , sparse_documents):  
            for rank, doc in enumerate(documents, start=1):
                key = (doc.metadata["source"], doc.metadata["page"], doc.page_content)
                ducuments_by_key[key] = doc
                scores_by_key[key]=   scores_by_key.get(key, 0) + 1/ (self.k_rrf_constant + rank)
            
        ranked = sorted(scores_by_key, 
                        key = scores_by_key.get, 
                        reverse=True #Descendig: higher the socre the better
                        )        
        return [ducuments_by_key[key] for key in ranked][:k] 
        
    def retrieve_documents_with_scores(self, query, k = 10):
        raise NotImplementedError

    