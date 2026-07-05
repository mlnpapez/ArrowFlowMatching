"""CPU smoke test of the corrected electro + faithful-reactron pipelines.

Exercises: arrow round-trip in chem, both collates, and one training_loss +
predict on a tiny real batch for ReactronFaithful and Electro.
"""

import torch

from chem import apply_arrow, be_matrix_from_smiles, electron_arrows, featurize_be, mol_from_mapped_smiles
from data import load_steps
from models.electro import Electro
from models.reactron import ReactronFaithful
from models.utils import CollateElectro, CollateReactronFaithful


def check_arrows(steps) -> None:
    ok = 0
    for reactant, product, _ in steps:
        if reactant == product:
            continue
        _, _, rbe = featurize_be(mol_from_mapped_smiles(reactant))
        pbe = be_matrix_from_smiles(product)
        arrows = electron_arrows(rbe, pbe)
        if arrows is None:
            continue
        cur = rbe.copy()
        for a in arrows:
            cur = apply_arrow(cur, a)
        assert (cur == pbe).all(), f"round-trip mismatch for {reactant}"
        ok += 1
    print(f"arrow round-trip verified on {ok} representable steps")


def check_model(model, collate, steps) -> None:
    batch = collate(steps)
    loss = model.training_loss(batch)
    print(f"{model.model_name}: training_loss = {float(loss):.4f}")
    assert torch.isfinite(loss), "non-finite loss"
    model.eval()
    with torch.no_grad():
        results = model.predict(batch, num_samples=5)
    hits = sum(bool(r.ranked) and r.ranked[0][0] == cp for r, cp in zip(results, batch["canonical_products"]))
    print(f"{model.model_name}: predict ran on {len(results)} steps, {hits} top-1 hits (untrained)")


def main() -> None:
    steps = load_steps("data/flower_new_dataset/val.txt", limit=64)
    check_arrows(steps)
    check_model(ReactronFaithful(dim=64, mp_iters=2, attn_layers=2, heads=4, pool_k=6),
                CollateReactronFaithful(eval_mode=True), steps)
    check_model(Electro(dim=64, ggnn_layers=2), CollateElectro(eval_mode=True), steps)
    print("SMOKE OK")


if __name__ == "__main__":
    main()
