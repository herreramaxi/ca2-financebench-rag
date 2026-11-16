from attr import dataclass
from pathlib import Path
import pandas as pd
from datasets import load_dataset
 
@dataclass
class DatasetManager:
    dataset_path:str = "PatronusAI/financebench"
    pdfs_dir:str = "pdfs"
    
    def load_dataset(self, force_reload:bool=False, top_n:int=None) -> pd.DataFrame:
        if not Path.exists(Path("financebench_train.parquet")) or force_reload:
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
            train_df.to_parquet("financebench_train.parquet", index=False)
        else:
            print("loading financebench_train.parquet...")
            
        train_df = pd.read_parquet("financebench_train.parquet")
        
        if top_n is not None:
            train_df = train_df.head(top_n)
        
        return train_df

                
            