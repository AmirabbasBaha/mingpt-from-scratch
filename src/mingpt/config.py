import dataclasses

import yaml


@dataclasses.dataclass
class Config:
    seed: int = 0
    corpus_seed: int = 0
    num_sentences: int = 3000

    d_model: int = 64
    num_heads: int = 4
    num_layers: int = 3
    d_ff: int = 256
    max_seq_len: int = 64

    epochs: int = 2000
    batch_size: int = 32
    learning_rate: float = 3e-4
    val_fraction: float = 0.1
    log_every: int = 100
    checkpoint_every: int = 500

    output_dir: str = "runs/default"

    def save(self, path: str):
        with open(path, "w") as f:
            yaml.safe_dump(dataclasses.asdict(self), f, sort_keys=False)

    @classmethod
    def load(cls, path: str) -> "Config":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        return cls(**data)
