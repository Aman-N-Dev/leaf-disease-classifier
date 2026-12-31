import torch
from pathlib import Path

device = 'mps' if torch.backends.mps.is_available() else ('cuda' if
torch.cuda.is_available() else 'cpu')
print('PyTorch version:', torch.__version__)
print('Using device:', device)

data_dir = Path('data/leaves_healthy_or_diseased')  # <-- update if folder name differs
for folder in sorted(data_dir.iterdir()):
    if folder.is_dir():
        count = sum(1 for p in folder.iterdir() if p.is_file() and not
        p.name.startswith('.'))
        print(f'  {folder.name}: {count} images')