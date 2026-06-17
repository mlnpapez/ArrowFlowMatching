"""CPU smoke test: each model's training_loss runs on a train-mode batch."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from data import read_steps
from models.flower import FlowER
from models.electro import Electro
from models.reactron import Reactron
from models.graph2smiles import Graph2SMILES
from models.molecular_transformer import MolecularTransformer
from models.mecht5 import MechT5
from models.mechllama import MechLlama
from models.utils import (
    CollateFlower, CollateElectro, CollateReactron,
    CollateGraph2SMILES, CollateMolecularTransformer, CollateMechLM,
)

steps = read_steps("data/flower_new_dataset/train.txt", limit=400)
batch = steps[:8]

cases = [
    ("flower", FlowER(emb_dim=128, enc_num_layers=2, enc_heads=4, enc_filter_size=128), CollateFlower(eval_mode=False)),
    ("electro", Electro(dim=64, ggnn_layers=2), CollateElectro(eval_mode=False)),
    ("reactron", Reactron(dim=64, mp_iters=2, attn_layers=2, heads=4), CollateReactron(eval_mode=False)),
    ("graph2smiles", Graph2SMILES(dim=64, heads=4, enc_layers=2, dec_layers=2, d_ff=128), CollateGraph2SMILES(eval_mode=False)),
    ("molecular_transformer", MolecularTransformer(dim=64, heads=4, enc_layers=2, dec_layers=2, d_ff=128), CollateMolecularTransformer(eval_mode=False)),
    ("mecht5", MechT5(d_model=64, d_ff=128, num_heads=4, num_layers=2), CollateMechLM(eval_mode=False)),
    ("mechllama", MechLlama(hidden_size=64, intermediate_size=128, num_attention_heads=4, num_hidden_layers=2), CollateMechLM(eval_mode=False)),
]

for name, model, coll in cases:
    model.build_vocab(steps)
    model.train()
    b = coll(batch)
    loss = model.training_loss(b)
    loss.backward()
    g = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    print(f"{name:24s} loss={loss.item():.4f}  grad_sum={g:.2f}  OK")
print("ALL MODELS OK")
