from pathlib import Path

def create_folder(path:str):
    if not path:
        return
    
    Path(path).mkdir(parents=True,exist_ok=True)
    
    
def create_experiments_folder_for(experiment_name: str, folder: str, experiments_root: str | Path = "experiments"):
    name = experiment_name if experiment_name else "."
    folder_path = Path(experiments_root) / name / folder
    create_folder(str(folder_path))

    return folder_path
    
    