from pathlib import Path

def create_folder(path:str):
    if not path:
        return
    
    Path(path).mkdir(parents=True,exist_ok=True)
    
    
def create_experiments_folder_for(experiment_name: str, folder: str):
    folder_path = f"{ "experiments/" + (experiment_name if experiment_name else ".")}/{folder}"
    create_folder(folder_path)
    
    return Path(folder_path)
    
    