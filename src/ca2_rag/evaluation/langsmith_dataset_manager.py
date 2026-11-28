from dataclasses import dataclass
from pandas import DataFrame
from langsmith import Client
from langsmith.schemas import Dataset
from langsmith.utils import LangSmithConflictError

@dataclass
class LangSmithDatasetManager:
    dataset_name: str
    dataset_version: str
    client = Client()

    def get_dataset_name(self):
        dataset_name = f'{self.dataset_name} - {self.dataset_version}'
        return dataset_name
            
    def create_dataset(self, dataframe: DataFrame, delete_if_exists= False):
        name = self.get_dataset_name()
        
        try:        
            
            if self.client.has_dataset(dataset_name=name):
                if delete_if_exists:
                    print(f"Dataset '{name}' already exists. Deleting existing dataset...")
                    self.client.delete_dataset(dataset_name=name)
                else:
                    print(f"Dataset '{name}' already exists. Skipping and retrieving from Langsmith...")
                    dataset = self.client.read_dataset(dataset_name=name)
                    return dataset

            dataset = self.client.create_dataset(dataset_name = name, description = name)
            self.create_examples(dataset,dataframe)
            print(f"Dataset '{name}' created successfully.")
            
            return dataset     

        except LangSmithConflictError as e:
            print(f"Error on creating Dataset '{name}': {str(e)}")  

    def create_examples(self, dataset: Dataset, df: DataFrame, split_name: str = 'train'):    
        print(f"Creating {len(df)} examples for split: {split_name}")

        example_ids = []
        for _,row in df.iterrows():
            example = self.client.create_example(
                dataset_id=dataset.id,            
                inputs= {
                    "id": row["financebench_id"],             
                    "company": row["company"],
                    "doc_name": row["doc_name"],
                    "question_type": row["question_type"],
                    "question_reasoning": row["question_reasoning"],
                    "question": row["question"],
                    "justification": row["justification"],
                },
                outputs= {
                    "reference": row["answer"],        
                    "evidence": row["evidence"]                         
                }          
            )

            example_ids.append(example.id)

        print(f"Set split name: {split_name}")
        self.client.update_examples(example_ids=example_ids,splits=[split_name] * len(example_ids))
                    
    def get_examples(self):
        dataset = self.client.read_dataset(dataset_name=self.get_dataset_name())
        examples = list(self.client.list_examples(dataset_id=dataset.id))
        return examples
