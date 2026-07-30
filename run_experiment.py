"""Main experiment runner with a GPU-friendly default."""

from src.core.gpu_ready_train import main as gpu_main


if __name__ == "__main__":
    gpu_main()