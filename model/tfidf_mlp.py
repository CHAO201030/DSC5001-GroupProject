from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


DEFAULT_WEIGHTS_FILE = "MLP_weights.pth"


def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class MLPClassifierModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=512, output_dim=2, drop_rate=0.2):
        super().__init__()
        
        self.device = get_device()

        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(drop_rate),

            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(drop_rate),

            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(),
            nn.Dropout(drop_rate),

            nn.Linear(hidden_dim // 4, output_dim)
        )
        
        self.to(self.device)

    def forward(self, x):
        return self.network(x.to(self.device)).squeeze(1)

    def _resolve_weights_path(self, path):
        raw = str(path)
        resolved = Path(raw)
        if resolved.is_dir() or raw.endswith(("/", "\\")):
            resolved = resolved / DEFAULT_WEIGHTS_FILE
        return resolved

    def save_weights(self, path):
        resolved = self._resolve_weights_path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), resolved)

    def load_weights(self, path):
        state = torch.load(
            self._resolve_weights_path(path),
            map_location=self.device,
        )
        self.load_state_dict(state)
        self.to(self.device)


class SparseFeatureDataset(Dataset):
    """Dataset returning row indices; densification happens in collate_fn.

    Sparse COO tensors do not support ``x[i]`` indexing, so the dataset only
    yields integer indices.  ``make_dataloader`` supplies a collate function
    that uses ``index_select`` on the full feature matrix and densifies only
    the current batch.
    """

    def __init__(self, features, labels):
        self.features = features
        self.labels = labels

    def __len__(self):
        return self.labels.shape[0]

    def __getitem__(self, index):
        return index


def make_dataloader(features, labels, batch_size=128, shuffle=True, seed=42):
    """Build a DataLoader over a (possibly sparse) feature tensor.

    features: torch.Tensor, shape (N, D); sparse COO is densified per batch.
    labels:   torch.Tensor or array-like, shape (N,).
    """
    labels = torch.as_tensor(labels)
    dataset = SparseFeatureDataset(features, labels)

    def collate(indices):
        idx = torch.as_tensor(indices, dtype=torch.long)
        x = features.index_select(0, idx)
        if x.is_sparse:
            x = x.to_dense()
        y = labels.index_select(0, idx)
        return x, y

    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collate,
        generator=generator,
    )