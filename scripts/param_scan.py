"""Verify parameter counts for the final size-sweep configs of every model.

Instantiates each model exactly as ``train.py`` does (Hydra compose + build_vocab)
for every ``(model, size)`` entry in ``submit_sizes.SIZES`` and prints its
trainable-parameter count, so the ladder can be checked (spans ~1-6M .. ~20M and
every override instantiates) before the 40 long training jobs are launched.
"""
import hydra
import models  # noqa: F401  registers all model classes
from hydra import compose, initialize
from data import load_steps
from scripts.submit_sizes import SIZES


def count(model_name: str, overrides: list[str], steps: list) -> int:
    """Instantiate ``model_name`` under ``overrides`` and return its param count."""
    with initialize(config_path="../configs", version_base=None):
        cfg = compose(config_name="default_train", overrides=[f"model={model_name}"] + overrides)
    model = hydra.utils.instantiate(cfg.model)
    model.build_vocab(steps)
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    steps = load_steps("data/flower_new_dataset/train.txt", limit=20000)
    for model_name, ladder in SIZES.items():
        print(f"==== {model_name} ====")
        for size, overrides in ladder.items():
            n = count(model_name, overrides, steps)
            print(f"  {size:6s} {n / 1e6:7.3f}M   {' '.join(overrides)}")


if __name__ == "__main__":
    main()
