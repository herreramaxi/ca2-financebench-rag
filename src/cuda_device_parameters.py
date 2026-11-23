import sys
from attr import dataclass
import torch
import os

@dataclass
class CudaDeviceParameters:
    def load(self):
        USE_CUDA = os.getenv("USE_CUDA", "false").lower() == "true"
        BATCH_SIZE = int(os.getenv("BATCH_SIZE", "8"))
        embedding_device = "cuda" if USE_CUDA and torch.cuda.is_available() else "cpu"
        embedding_options = {"model_kwargs": {"device": embedding_device}}
        if embedding_device == "cuda":
            embedding_options["encode_kwargs"] = {"batch_size": BATCH_SIZE}

        print(f"Embedding device: {embedding_device}")
        print("Kernel:", sys.executable)
        print("PyTorch:", torch.__version__)
        print("CUDA build:", torch.version.cuda)
        print("CUDA available:", torch.cuda.is_available())
        if embedding_device == "cuda":
            print("CUDA BATCH_SIZE:", BATCH_SIZE)
            print("CUDA get_device_properties:", torch.cuda.get_device_properties())
    
        return embedding_device, embedding_options

