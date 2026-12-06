from dataclasses import dataclass
from langchain.chat_models import BaseChatModel
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pandas import DataFrame

from ca2_rag.llm import get_embeddings
from ca2_rag.rag.generation.generation_pipeline import GenerationPipeline
from ca2_rag.rag.indexing.indexing_pipeline import IndexingPipeline
from ca2_rag.rag.optimization.post_retrieval.generation_pipeline_optimized import GenerationPipelineOptimized
from ca2_rag.rag.optimization.post_retrieval.reranker_cohere import ReRankerCohere
from ca2_rag.rag.optimization.pre_retrieval.indexing_pipeline_optimized import IndexingPipelineOptimized
from ca2_rag.rag.optimization.retrieval.retriever_hybrid_rrf_weighted import RetrieverHybridRRFWeighted
from ca2_rag.rag.retrieval.retriever_bm25 import RetrieverBM25
from ca2_rag.rag.retrieval.retriever_faiss import RetrieverFAISS
from ca2_rag.timed import timed

@dataclass
class RagFactory():     
    embedding_model:str = "text-embedding-3-large"
    chunk_size: int = 1000
    chunk_overlap: int = 100
    
    @timed
    def build_baseline_rag( self,  
                            model: BaseChatModel,
                            dataframe: DataFrame,
                            experiment_name:str = "Final",
                            override_index : bool = False,
                            experiments_root: str = "experiments"):                
        index_pipeline = IndexingPipeline(
            experiment_name=experiment_name,
            suffix= "baseline",
            override_index=override_index,
            experiments_root=experiments_root,
            loader=PyMuPDFLoader, 
            text_splitter=RecursiveCharacterTextSplitter(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap),
            embeddings=get_embeddings(self.embedding_model, show_progress_bar=True)
        )

        index = index_pipeline.invoke(dataframe)
        retriever = RetrieverFAISS(index=index)
        generation_pipeline = GenerationPipeline(retriever = retriever, model = model)
        
        return generation_pipeline

    @timed
    def build_hybrid_rag(  self,
                            model: BaseChatModel,
                            dataframe: DataFrame,
                            experiment_name:str = "Final",
                            override_index : bool = False,
                            experiments_root: str = "experiments"):                
        index_pipeline = IndexingPipeline(
            experiment_name=experiment_name,
            suffix= "hybrid",
            override_index=override_index,
            experiments_root=experiments_root,
            loader=PyMuPDFLoader, 
            text_splitter=RecursiveCharacterTextSplitter(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap),
            embeddings=get_embeddings(self.embedding_model, show_progress_bar=True),
            bm25_enabled=True
        )

        index = index_pipeline.invoke(dataframe)
        dense_retriever = RetrieverFAISS(index=index)
        sparse_retriever = RetrieverBM25(index_pipeline.bm25_retriever)
        hybrid_retriever = RetrieverHybridRRFWeighted(dense_retriever= dense_retriever, sparse_retriever=sparse_retriever)
        generation_pipeline = GenerationPipeline(retriever = hybrid_retriever, model = model)
        
        return generation_pipeline
     
    @timed
    def build_optimized_rag(    self,
                                model: BaseChatModel,
                                dataframe: DataFrame,
                                experiment_name:str = "Final",
                                override_index : bool = False,
                                citation_enabled: bool = False,
                                experiments_root: str = "experiments"):                
            index_pipeline = IndexingPipelineOptimized(
                experiment_name=experiment_name,
                suffix= "optimized",
                override_index=override_index,
                experiments_root=experiments_root,
                loader=PyMuPDFLoader, 
                text_splitter=RecursiveCharacterTextSplitter(chunk_size=self.chunk_size, chunk_overlap=self.chunk_overlap),
                embeddings=get_embeddings(self.embedding_model, show_progress_bar=True),
                bm25_enabled=True          
            )
    
            index = index_pipeline.invoke(dataframe)
            dense_retriever = RetrieverFAISS(index=index)
            sparse_retriever = RetrieverBM25(index_pipeline.bm25_retriever)
            hybrid_retriever = RetrieverHybridRRFWeighted(dense_retriever= dense_retriever, sparse_retriever=sparse_retriever)
            reranker = ReRankerCohere(hybrid_retriever)
            generation_pipeline = GenerationPipelineOptimized(retriever = reranker, model = model, citation_enabled=citation_enabled)
            
            return generation_pipeline
    
