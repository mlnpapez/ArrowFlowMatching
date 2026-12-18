"""R6. Validity read by a checker independent of RDKit.

Validity in the paper is decided by RDKit, the implementation the table of local
states is enumerated against.  Here every candidate of ``experiment_budget`` on
the random part of the analysis subset is read by Open Babel instead, and checked
against the Lewis rules computed from first principles.  For an atom of a main
group element with ``V`` valence electrons, formal charge ``q`` and ``b`` bonding
pairs (hydrogens included), its non-bonding electrons are ``n = V - q - b``.  The
atom is valid when ``n >= 0`` and, for hydrogen and the second period, when its
shell ``n + 2b`` holds at most two and eight electrons.  Atoms of the other
elements are only asked ``n >= 0``, and atoms of the transition metals are not
checked.  The recorded products of the same steps calibrate the checker.
``afm_lewis`` is Arrow Flow Matching decoded with its table restricted to the
Lewis rules (:func:`scripts.utils.lewis_table`), which needs no retraining, and
Both FlowER models are read as decoded and after the filter and resampling of
``experiment_budget``.

Run from the repository root::

    python -m scripts.experiment_checker                 # submit one CPU job
    python -m scripts.experiment_checker --report-only   # the table

Outputs in ``outputs/experiment_checker``: ``results.pkl`` and ``tables.md``.
"""
import numpy as np
from openbabel import openbabel as ob

from scripts.experiment_budget import variants
from scripts.utils import ANALYSIS_CPU, SHELL, experiment, load_results, markdown, pmap, save_markdown

ob.obErrorLog.SetOutputLevel(0)

NAME = "experiment_checker"
CORES = 32
#: Valence electrons of the main-group elements of the data.
VALENCE = {"H": 1, "Li": 1, "Na": 1, "K": 1, "Cs": 1, "Be": 2, "Mg": 2, "Ca": 2, "Sr": 2, "Ba": 2, "Zn": 2, "Hg": 2,
           "B": 3, "Al": 3, "Ga": 3, "In": 3, "Tl": 3, "C": 4, "Si": 4, "Ge": 4, "Sn": 4, "Pb": 4, "N": 5, "P": 5,
           "As": 5, "Sb": 5, "Bi": 5, "O": 6, "S": 6, "Se": 6, "Te": 6, "F": 7, "Cl": 7, "Br": 7, "I": 7}
#: The rows, each a job of ``experiment_budget`` and the variant of its candidates.
ROWS = (("afm", "raw"), ("afm_lewis", "raw"), ("flower_discrete", "raw"), ("flower_discrete", "resampled"),
        ("flower", "raw"), ("flower", "resampled"))
LABELS = {"afm": "Arrow Flow Matching", "afm_lewis": "Arrow Flow Matching, table under the Lewis rules",
          "flower_discrete": "Discrete FlowER", "flower_discrete/resampled": "Discrete FlowER + filter + resample",
          "flower": "Continuous FlowER", "flower/resampled": "Continuous FlowER + filter + resample"}


def lewis(smiles: str) -> tuple[bool, bool]:
    """Whether Open Babel reads a SMILES, and whether every main-group atom obeys the Lewis rules."""
    conversion = ob.OBConversion()
    conversion.SetInFormat("smi")
    mol = ob.OBMol()
    read = bool(smiles) and conversion.ReadString(mol, smiles)
    table = ob.GetSymbol
    atoms = [(table(a.GetAtomicNum()), a.GetFormalCharge(), a.GetExplicitValence() + a.GetImplicitHCount())
             for a in ob.OBMolAtomIter(mol)] if read else []
    rules = all(VALENCE[s] - q - b >= 0 and VALENCE[s] - q - b + 2 * b <= SHELL.get(s, 99)
                for s, q, b in atoms if s in VALENCE)
    return read, read and rules


def key(model: str, variant: str) -> str:
    """The key of a row, its job alone for the candidates as decoded."""
    return model if variant == "raw" else f"{model}/{variant}"


def compute() -> dict:
    """The Lewis reading of every candidate of the paper's protocol, and of the recorded products."""
    runs = {m: load_results("experiment_budget", f"{m}.pkl") for m, _ in ROWS}
    out = {"recorded": pmap(lewis, runs["afm"]["product"], 256)}
    for model, variant in ROWS:
        run = runs[model]
        picked = variants(run, model)[variant]
        names = [run["canonical"][i][k] for i, r in enumerate(picked) for k in r["kept"]]
        rdkit = [run["flags"][i][k][0] for i, r in enumerate(picked) for k in r["kept"]]
        out[key(model, variant)] = {"lewis": pmap(lewis, names, 256), "rdkit": rdkit}
    return out


def report(results: dict) -> None:
    """Agreement of the Lewis checker with RDKit on every model's candidates."""
    recorded = np.array(results["recorded"])
    rows = [["recorded products", str(len(recorded)), f"{recorded[:, 0].mean():.5f}", f"{recorded[:, 1].mean():.5f}",
             "--", "--", "--"]]
    for name in (key(m, v) for m, v in ROWS):
        lw, rd = np.array(results[name]["lewis"]), np.array(results[name]["rdkit"])
        rows.append([LABELS[name], str(len(rd)), f"{lw[:, 0].mean():.5f}", f"{lw[:, 1].mean():.5f}",
                     f"{rd.mean():.5f}", str(int((rd & ~lw[:, 1]).sum())), str(int((~rd & lw[:, 1]).sum()))])
    text = ("### Validity read by Open Babel and the Lewis rules, random test steps, ten candidates per step\n\n"
            + markdown(["candidates", "number", "Open Babel reads", "Lewis-valid", "RDKit-valid",
                        "RDKit-valid, Lewis-invalid", "RDKit-invalid, Lewis-valid"], rows))
    save_markdown(NAME, "tables.md", text)
    print(text)


if __name__ == "__main__":
    experiment(NAME, compute, report, ANALYSIS_CPU, cpus=CORES)
