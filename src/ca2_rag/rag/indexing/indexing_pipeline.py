import pickle

from attr import dataclass
from langchain.embeddings import Embeddings
from langchain_community.retrievers import BM25Retriever
from pandas import DataFrame
from tqdm.auto import tqdm
from pathlib import Path
from langchain_core.document_loaders import BaseLoader
from langchain_text_splitters import TextSplitter
from langchain_community.vectorstores import FAISS
from ca2_rag.utils import create_experiments_folder_for
from ca2_rag.timed import timed

@dataclass
class IndexingPipeline:
    loader:type[BaseLoader]
    text_splitter: TextSplitter
    embeddings: Embeddings
    experiment_name:str = ""
    suffix:str = ""
    indexes_folder_path:str = "vectorestores"
    override_index:bool = False
    bm25_enabled:bool  = False
    bm25_retriever: BM25Retriever | None = None
    experiments_root: str = "experiments"
    
    def load_and_split(self, path):
        docs = self.loader(path).load()
        return self.text_splitter.split_documents(docs)   

    @timed
    def invoke(self, dataframe: DataFrame):     
        embedding_model_name = (getattr(self.embeddings,"model_name", None) or self.embeddings.model or "model_NA").replace("/", "_")        
        folder_path = create_experiments_folder_for(self.experiment_name, self.indexes_folder_path, self.experiments_root)
        index_path =  folder_path / embedding_model_name / self.suffix
        bm25_path = index_path / "bm25"
         
        if not Path.exists(index_path) or self.override_index:
            
            if self.override_index:
                print(f"override_index is True, index will be overriden: {index_path}...")
            else:
                print(f"Index file not found, creating '{index_path}'...")
                
            doc_paths = sorted(dataframe['doc_path'].unique())
            vectorstore = None
            all_chunks = []            
            
            for path in tqdm(doc_paths, "Loading PDFs"):           
                loader_instance = self.loader(path)
                documents = loader_instance.load()    
                chunks= self.text_splitter.split_documents(documents)
                all_chunks.extend(chunks)
            
            # tqdm.write(f"Embedding {path}: {len(chunks):,} chunks")
            
            print(f"Indexing {len(doc_paths)} documents...")
            vectorstore = FAISS.from_documents(documents=all_chunks,embedding=self.embeddings)                                    
            vectorstore.save_local(index_path)   
            print(f"Saved {len(all_chunks):,} chunks to index {index_path}") 
            
            if self.bm25_enabled:
                print(f"Indexing (BM25) {len(doc_paths)} documents...")
                self.bm25_retriever = BM25Retriever.from_documents(all_chunks)                    
                with bm25_path.open("wb") as f:
                    pickle.dump(self.bm25_retriever, f)     
            
        print(f"Loading index: {index_path}")
        index = FAISS.load_local(folder_path=index_path, embeddings=self.embeddings, allow_dangerous_deserialization=True)
        if self.bm25_enabled:            
            with bm25_path.open("rb") as f:
                print(f"Loading bm25 index: {bm25_path}")
                self.bm25_retriever = pickle.load(f)
                
        return index
                