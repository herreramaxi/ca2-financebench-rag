from attr import dataclass
from langchain.embeddings import Embeddings
from langchain_community.retrievers import BM25Retriever
from pandas import DataFrame
from tqdm.auto import tqdm
from pathlib import Path
from langchain_core.document_loaders import BaseLoader
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_community.document_loaders import PyPDFLoader # extreamly slow
from langchain_text_splitters import TextSplitter
from langchain_community.vectorstores import FAISS
import time
from concurrent.futures import ThreadPoolExecutor

@dataclass
class IndexingPipeline:
    index_name:str 
    loader:type[BaseLoader]
    text_splitter: TextSplitter
    embeddings: Embeddings
    indexes_folder_path:str = "vectorestores"
    override_index:bool = False
    bm25_enabled:bool  = False
    bm25_retriever: BM25Retriever | None = None
    
    def load_and_split(self, path):
        docs = self.loader(path).load()
        return self.text_splitter.split_documents(docs)   

    def invoke(self, dataframe: DataFrame):     
        start_time = time.time()  
        index_path = Path(self.indexes_folder_path) / self.index_name      
           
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
        else:
            print(f"Loading Index: '{index_path}'...")
            
        index = FAISS.load_local(folder_path=index_path, embeddings=self.embeddings, allow_dangerous_deserialization=True)
        
        print(f"--- %s seconds ---" % (time.time() - start_time))
        return index
                