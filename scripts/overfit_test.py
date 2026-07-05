"""Overfit ReactronFaithful + Electro on a tiny batch to confirm they learn."""
import torch
from data import load_steps
from models.electro import Electro
from models.reactron import ReactronFaithful
from models.utils import CollateElectro, CollateReactronFaithful

def overfit(model, collate, steps, steps_n=120):
    batch = collate(steps)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    model.train()
    first = None
    for i in range(steps_n):
        opt.zero_grad()
        loss = model.training_loss(batch)
        loss.backward(); opt.step()
        if i == 0: first = float(loss)
    model.eval()
    with torch.no_grad():
        res = model.predict(batch, 5)
    hits = sum(bool(r.ranked) and r.ranked[0][0]==cp for r,cp in zip(res, batch["canonical_products"]))
    print(f"{model.model_name}: loss {first:.3f} -> {float(loss):.3f}, top-1 {hits}/{len(res)}")

steps = load_steps("data/flower_new_dataset/val.txt", limit=32)
overfit(ReactronFaithful(dim=64, mp_iters=2, attn_layers=2, heads=4, pool_k=8), CollateReactronFaithful(True), steps)
overfit(Electro(dim=64, ggnn_layers=2), CollateElectro(True), steps)
print("OVERFIT OK")
