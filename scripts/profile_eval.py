"""Profile the first few evaluation batches to localise the startup cost.

Usage (SLURM only)::

    srun -p amdgpufast --cpus-per-task=16 --mem=128000 --gres=gpu:1 --mpi=none \
        python scripts/profile_eval.py reactron
        python scripts/profile_eval.py graph2smiles
"""

from __future__ import annotations

import os
import sys
import time

import torch
from omegaconf import OmegaConf

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import hydra
import models  # noqa: F401  registers model classes
from data import MechDataModule

ROOT = "data/flower_new_dataset"

_COLLATE = {
    "reactron": "models.utils.CollateReactron",
    "electro": "models.utils.CollateElectro",
    "flower": "models.utils.CollateFlower",
    "graph2smiles": "models.utils.CollateGraph2SMILES",
    "molecular_transformer": "models.utils.CollateMolecularTransformer",
    "mecht5": "models.utils.CollateMechLM",
    "mechllama": "models.utils.CollateMechLM",
}
_TARGET = {
    "reactron": "models.reactron.Reactron",
    "electro": "models.electro.Electro",
    "graph2smiles": "models.graph2smiles.Graph2SMILES",
    "molecular_transformer": "models.molecular_transformer.MolecularTransformer",
    "mecht5": "models.mecht5.MechT5",
    "mechllama": "models.mechllama.MechLlama",
}


def main(name: str) -> None:
    collate = {"_target_": _COLLATE[name]}
    if name == "graph2smiles":
        collate["explicit_h"] = False
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "eval_batch_size": 256,
            "num_workers": 16,
            "data": {"root": ROOT, "test_limit": None},
            "model": {"collate_fn": collate},
        }
    )
    dm = MechDataModule(cfg)
    t0 = time.perf_counter()
    dm.setup("test")
    print(f"setup('test'): {time.perf_counter() - t0:.2f} s", flush=True)

    ckpt = torch.load(f"outputs/runs/{name}/checkpoints/best.ckpt", map_location="cpu", weights_only=False)
    model = hydra.utils.instantiate({"_target_": _TARGET[name], **ckpt["hyper_parameters"]})
    model.on_load_checkpoint(ckpt)
    model.load_state_dict(ckpt["state_dict"])
    model = model.cuda().eval()

    loader = dm.test_dataloader()
    t0 = time.perf_counter()
    it = iter(loader)
    batch = next(it)
    print(f"iter + first batch: {time.perf_counter() - t0:.2f} s  (size {len(batch['reactants'])})", flush=True)

    def to_cuda(b):
        return {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in b.items()}

    for i in range(3):
        b = to_cuda(batch)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model.predict(b, 10)
        torch.cuda.synchronize()
        print(f"  predict batch {i}: {time.perf_counter() - t0:.2f} s", flush=True)
        batch = next(it)


if __name__ == "__main__":
    main(sys.argv[1])
