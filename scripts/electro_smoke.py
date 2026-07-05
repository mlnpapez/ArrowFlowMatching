"""CPU smoke + overfit test of the faithful fixed-parity ELECTRO."""
import torch
from data import load_steps
from models.electro import Electro
from models.utils import CollateElectro

steps = load_steps("data/flower_new_dataset/val.txt", limit=48)
collate = CollateElectro(eval_mode=True)
batch = collate(steps)
m = Electro(dim=64, ggnn_layers=3)
loss = m.training_loss(batch)
print(f"initial loss {float(loss):.4f}")
assert torch.isfinite(loss)
opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
m.train()
for i in range(150):
    opt.zero_grad(); l = m.training_loss(batch); l.backward(); opt.step()
print(f"overfit loss {float(l):.4f}")
m.eval()
with torch.no_grad():
    res = m.predict(batch, 5)
hits = sum(bool(r.ranked) and r.ranked[0][0]==cp for r,cp in zip(res, batch["canonical_products"]))
print(f"overfit top-1 {hits}/{len(res)}")
print("ELECTRO SMOKE OK")
