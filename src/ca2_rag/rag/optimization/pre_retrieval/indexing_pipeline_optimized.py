import pickle
from dataclasses import dataclass, field
from langchain.embeddings import Embeddings
from langchain_community.retrievers import BM25Retriever
from langsmith import BaseModel
from pandas import DataFrame
from tqdm.auto import tqdm
from pathlib import Path
from langchain_core.document_loaders import BaseLoader
from langchain_text_splitters import TextSplitter
from langchain_community.vectorstores import FAISS
from ca2_rag.llm import get_llm
from ca2_rag.rag.optimization.pre_retrieval.documents_summarizer import DocumentsSummarizer
from ca2_rag.utils import create_experiments_folder_for
from ca2_rag.timed import timed

@dataclass
class IndexingPipelineOptimized:
    loader:type[BaseLoader]
    text_splitter: TextSplitter
    embeddings: Embeddings
    use_summary: bool = False
    model: BaseModel = field(
        default_factory=lambda: get_llm("openai/gpt-oss-120b", reasoning_effort="low")
    )   
    experiment_name:str = ""
    suffix:str = ""
    indexes_folder_path:str = "vectorestores"
    override_index:bool = False
    bm25_enabled:bool  = False
    bm25_retriever: BM25Retriever | None = None
    summarizer : DocumentsSummarizer | None = None
    
    def __post_init__(self):
        self.summarizer = DocumentsSummarizer(self.model)
    
    def load_and_split(self, path):
        docs = self.loader(path).load()
        return self.text_splitter.split_documents(docs)   

    @timed
    def get_doc_summary(self, documents, top_pages:int = 20):
        doc_summary = ""
        
        if self.use_summary:
            if not self.model:
                raise ValueError("Provide Model as parameter when use_summary is enabled")
                        
            filtered= documents[:top_pages] if top_pages else documents
            #take the first 20 pages so llm calls go faster and we get a relevant summary of the doc wihtout wasting lot of tokens and time
            full_doc_content = "\n".join(d.page_content for d in filtered)
            print(f"full content: {len(full_doc_content)}")
            # summary_prompt = f"Summarize the given document in a single paragraph\ndocument: {full_doc_content}"
            # summary_prompt = f"""Summarize this document in at most 50 words.
            #     The summary will be prepended to text chunks to improve retrieval relevance.
            #     Focus on the most important information and return only the summary.

            #     <document>
            #     {full_doc_content}
            #     </document>"""
            summary_prompt = f"""Describe the document in at most 50 words for contextual retrieval.
                Focus on what the document covers rather than summarizing specific results.
                Return only the summary.

                <document>
                {full_doc_content}
                </document>"""
            doc_summary = self.model.invoke(summary_prompt).text
        return doc_summary            
            
    @timed
    def invoke(self, dataframe: DataFrame):     
        embedding_model_name = (getattr(self.embeddings,"model_name", None) or self.embeddings.model or "model_NA").replace("/", "_")        
        folder_path = create_experiments_folder_for(self.experiment_name, self.indexes_folder_path)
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
                doc_summary =  self.summarizer.get_docs_summary(documents) if self.use_summary else ""
                
                for chunk in chunks:
                    original_content = chunk.page_content
                    page = chunk.metadata["page"] + 1
                    stem = Path(chunk.metadata["source"]).stem  # from '../pdfs/3M_2018_10K.pdf' to "3M_2018_10K"
                    parts= stem.split("_") # I should get: 3M, 2018, 10K
                    prefix = f"page: {page}"

                    if len(parts) == 3:
                        company, year, form = parts
                        prefix+= f", company: {company}, year: {year}, form: {form}"
                        chunk.metadata["company"] = company
                        chunk.metadata["year"] = year
                        chunk.metadata["form"] = form
                    else:
                        print(f"skipping chunk prefix (company, year, form) for stem: {stem}")

                    chunk.metadata["original_content"] = original_content
                    chunk.metadata["prefix"] = prefix
                    chunk.metadata["document_summary"] = doc_summary

                    embedded = prefix
                    if doc_summary:
                        embedded+= f"\ndocument summary: {doc_summary}"

                    chunk.page_content = f"{embedded}\n\n{original_content}"
                    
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
                