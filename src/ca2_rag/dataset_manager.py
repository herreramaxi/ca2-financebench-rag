from attr import dataclass
from pathlib import Path
import pandas as pd
from datasets import load_dataset

from ca2_rag.utils import create_experiments_folder_for
 
@dataclass
class DatasetManager:
    experiments_folder_path: str = ""
    dataset_path:str = "PatronusAI/financebench"
    pdfs_dir:str = "../pdfs"
    dataset_folder= "datasets"
    experiments_root: str = "experiments"
        
    def load_dataset(self, force_reload:bool=False, top_n:int=None) -> pd.DataFrame:   
        folder_path = create_experiments_folder_for(self.experiments_folder_path, self.dataset_folder, self.experiments_root)           
        top_n_suffix = f"_{top_n}" if top_n else ""
        file_path = folder_path / f"{"financebench_train"}{top_n_suffix}.parquet"
        if not Path.exists(Path(file_path)) or force_reload:
            print("financebench_train.parquet does not exist or force_reload is True, loading dataset from HuggingFace...")
            
            train_ds = load_dataset(self.dataset_path, split="train")
            train_df = train_ds.to_pandas()    
            
            #Ensure that for every row document there is a pdf associated
            pdf_dir = Path(self.pdfs_dir)                
            train_df = train_df.loc[
                lambda df: df['doc_name'].map(
                    lambda name: (pdf_dir / f"{name}.pdf").exists()
                )
            ]
            train_df['doc_path'] = f"{self.pdfs_dir}/" + train_df['doc_name'] + ".pdf"
                                
            if top_n is not None:
                train_df = train_df.head(top_n)
                
            train_df.to_parquet(file_path, index=False)
            print(f"Saved dataset: {file_path}")
        else:
            print(f"loading {file_path}...")
            
        train_df = pd.read_parquet(file_path)

        
        return train_df

                
            