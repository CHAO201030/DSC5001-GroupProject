from dataclasses import dataclass


@dataclass
class ExperimentParam:
    """Hyperparameters shared by experiment 2 and experiment 3."""

    exp_name: str = "e2"
    hidden_dim: int = 256
    drop_rate: float = 0.4
    lr: float = 1e-3
    weight_decay: float = 1e-2
    batch_size: int = 128
    valid_batch_size: int = 512
    epochs: int = 100
    patience: int = 3
    min_delta: float = 0.0
    seed: int = 42
    output_dim: int = 2

    # Experiment 3 (frozen sentence encoder) only.
    sentence_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_seq_length: int = 256
    embedding_batch_size: int = 64

    @property
    def weights_filename(self) -> str:
        return f"{self.exp_name}_MLP_weights_{self.hidden_dim}.pth"

    @property
    def record_filename(self) -> str:
        return f"{self.exp_name}_MLP_train_record_{self.hidden_dim}.json"
