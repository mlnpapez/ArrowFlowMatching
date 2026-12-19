"""The move alphabet of Arrow Flow Matching v1, and the bridge that writes a step in it.

A bond--electron matrix is read as an occupation-number configuration of a
lattice gas: the sites are the matrix positions, one lone-pair site per atom on
the diagonal and one bond site per atom pair off it, and the particles are Lewis
electron pairs.  A move is a hop of one particle between two sites sharing an
atom, which is what a chemist draws as a curly arrow, so it is the difference of
two unit occupations and leaves the valence-electron count unchanged as an
algebraic identity.

Frozen interface.  The move codes, their increments and the extents below fix
what a released v1 checkpoint's head is a distribution over.

Notes
-----
Off the diagonal a matrix entry counts electron *pairs* (the bond order); on the
diagonal it counts *electrons*.  That unit mismatch is inherited from the data
format, and it is what makes each move's increments cancel in electrons:
``DII + DJJ + 2 * DIJ == 0`` row by row of the tables below.
"""

from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from rdkit import Chem, RDLogger

from arrow_flow_matching.attention import NUM_BOND_VALUES, NUM_LONE_VALUES
from arrow_flow_matching.chem import (
    ELEM_LIST,
    composition,
    extract_changes,
    product_mapped_smiles_from_be,
    searched_arrows,
)

RDLogger.DisableLog("rdApp.*")


#: Move-type codes, in the order the head scores them:
#:
#: ``LONE_TO_BOND``
#:     a lone pair on ``i`` becomes a bonding pair shared with ``j`` -- the
#:     nucleophilic attack drawn as an arrow from a lone pair to an atom;
#: ``BOND_TO_LONE``
#:     the bond ``i-j`` breaks heterolytically, both its electrons localising as
#:     a lone pair on ``j``;
#: ``HOMOLYSIS``
#:     the bond ``i-j`` breaks homolytically, one electron to each atom;
#: ``COLLIGATION``
#:     one single electron on each of ``i`` and ``j`` pairs into a bond -- the
#:     reverse of homolysis.
#:
#: The first two move one electron *pair* and are ordered in ``(i, j)``; the last
#: two move one *electron* to each atom and are symmetric, so they are offered on
#: the upper triangle only.  The four are closed under inversion -- reversing a
#: ``LONE_TO_BOND`` is a ``BOND_TO_LONE`` with its atoms swapped, and homolysis
#: and colligation are each other's reverse -- so a chain can always undo its last
#: move, and no reachable state has an empty candidate list.
LONE_TO_BOND, BOND_TO_LONE, HOMOLYSIS, COLLIGATION = range(4)
NUM_MOVES = 4
#: The name of each move type, which is how an arrow is reported to a reader.
#: Stable across versions: an index into this tuple is an internal detail, the
#: name is the interface.
MOVE_NAMES = ("lone_to_bond", "bond_to_lone", "homolysis", "colligation")

#: Increments of the three entries a move touches -- ``x[i,i]``, ``x[j,j]`` and
#: ``x[i,j] == x[j,i]`` -- one entry per move type.  Every move of every type
#: changes exactly these three entries, which is what lets the admissibility
#: test, the state update and the loss each be written once for all four types.
DII = (-2, 0, 1, -1)
DJJ = (0, 2, 1, -1)
DIJ = (1, -1, -1, 1)
#: Whether a move type is unchanged by swapping its two atoms.
SYMMETRIC = (False, False, True, True)

#: Where a move type is offered: on every ordered pair of distinct atoms, on the
#: upper triangle only (a type unchanged by swapping its atoms), or on the
#: diagonal only (a type that touches one atom).
ORDERED, UPPER, DIAGONAL = range(3)


@dataclass(frozen=True)
class Alphabet:
    """The elementary events of a chain, :data:`NUM_MOVES` types over atom pairs.

    Every event type adds ``dii`` to ``x[i, i]``, ``djj`` to ``x[j, j]`` and ``dij``
    to ``x[i, j] == x[j, i]``, and is offered on the pairs its ``placement`` names.
    An event of a type with ``placement`` :data:`DIAGONAL` has ``i == j`` and
    ``djj == dij == 0``, so it changes ``x[i, i]`` by ``dii`` alone.
    """

    dii: tuple[int, ...]
    djj: tuple[int, ...]
    dij: tuple[int, ...]
    placement: tuple[int, ...]


#: The paper's alphabet, the four moves above, each of which conserves electrons.
ARROWS = Alphabet(DII, DJJ, DIJ, (ORDERED, ORDERED, UPPER, UPPER))
#: The ablation's alphabet, a unit change of one matrix entry.  ``LONE_UP`` and
#: ``LONE_DOWN`` add and remove one lone-pair electron of an atom, ``BOND_UP`` and
#: ``BOND_DOWN`` raise and lower the order of one bond.  No event conserves
#: electrons, and each move of :data:`ARROWS` is the sum of three of them.
LONE_UP, LONE_DOWN, BOND_UP, BOND_DOWN = range(4)
INCREMENTS = Alphabet((1, -1, 0, 0), (0, 0, 0, 0), (0, 0, 1, -1), (DIAGONAL, DIAGONAL, UPPER, UPPER))
ALPHABETS = {"arrows": ARROWS, "increments": INCREMENTS}

#: Highest bond order the reconstruction can express (``chem._ELECTRON_TO_BOND``
#: covers single, double and triple bonds only).
MAX_BOND = NUM_BOND_VALUES - 1
#: Widest lone-pair electron count representable, fixed by the entry alphabet the
#: encoder shares with ``flower_discrete``; the dataset reaches exactly 14, so the
#: alphabet is tight.
MAX_DIAG = NUM_LONE_VALUES - 1
#: Widest bonding-pair count the validity table covers.  The dataset's own maximum
#: is 9, on chromium; the margin costs only table rows, and a state beyond the
#: extent is inadmissible, so the only effect of a bound set too tight would be to
#: make a legitimate molecule unstoppable.
MAX_BETA = 12

#: Valence electrons in a filled second-row shell.  A probe's fluorine ligand is
#: given ``_OCTET - 2 * order`` lone-pair electrons, which fills its octet exactly
#: at every bond order, so that only the probed atom can make a probe fail.
_OCTET = 8

#: Where the enumerated validity table is cached.  It depends only on RDKit and
#: :data:`chem.ELEM_LIST`, not on any dataset, so it lives beside this module.
_TABLE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_table.npy")
_TABLE: np.ndarray | None = None


def _partitions(total: int, largest: int = MAX_BOND) -> list[tuple[int, ...]]:
    """Every way of splitting ``total`` bonding pairs into bonds of order <= ``largest``.

    A bonding-pair count says how many pairs an atom shares, not how they are
    distributed over its neighbours, and the two are not interchangeable to the
    reconstruction: three pairs spread over three single bonds survive the round
    trip where the same three concentrated into one triple bond need not.  The
    table has to hold for whichever the model produces, so a local state is
    admitted only when every splitting of it survives.
    """
    if total == 0:
        return [()]
    return [
        (first, *rest)
        for first in range(min(total, largest), 0, -1)
        for rest in _partitions(total - first, first)
    ]


def probe_smiles(symbol: str, diag: int, orders: tuple[int, ...]) -> tuple[str, int]:
    """Rebuild the probe molecule of one splitting of a local state.

    The probe is the smallest molecule realising the state: the atom carrying
    ``diag`` lone-pair electrons, bonded to one fluorine per entry of ``orders``
    at that bond order, each fluorine given the lone-pair count that fills its
    octet exactly so that it is never itself the reason a probe fails.  The probe
    is passed through the very function the evaluation uses to rebuild a predicted
    product.

    Parameters
    ----------
    symbol : str
        Element symbol.
    diag : int
        Lone-pair electron count on the probe atom.
    orders : tuple of int
        One bond order per ligand.

    Returns
    -------
    tuple of (str, int)
        The rebuilt SMILES and the electron count the probe matrix specifies.
    """
    parser = Chem.SmilesParserParams()
    parser.removeHs = False
    parser.sanitize = False
    template = Chem.MolFromSmiles(
        f"[{symbol}:1]" + "".join(f"([F:{k + 2}])" for k in range(len(orders))), parser
    )
    template.UpdatePropertyCache(strict=False)
    matrix = np.zeros((1 + len(orders), 1 + len(orders)))
    matrix[0, 0] = diag
    for k, order in enumerate(orders):
        matrix[0, k + 1] = matrix[k + 1, 0] = order
        matrix[k + 1, k + 1] = _OCTET - 2 * order
    return product_mapped_smiles_from_be(template, matrix), int(matrix.sum())


def _probe(symbol: str, diag: int, orders: tuple[int, ...]) -> bool:
    """Does one splitting of a local state survive the evaluation intact?

    The probe of :func:`probe_smiles` is passed through the very function the
    evaluation uses to score a predicted product, and both scored properties are
    required back unchanged: the molecule must parse, and it must still carry the
    electrons the matrix put into it.

    Requiring the second is what a parse test alone misses.  RDKit constrains the
    valence of main-group elements only, so a parse test admits states such as a
    doubly bonded hydrogen; those parse, but the metric re-reads them through
    RDKit's hydrogen handling and recovers a different formal charge, and so a
    different electron count, from the one the matrix specified.  Building the
    table against both checks is what makes "the chain may stop here" and "the
    metric will score this a success" the same statement.

    Parameters
    ----------
    symbol : str
        Element symbol.
    diag : int
        Lone-pair electron count on the probe atom.
    orders : tuple of int
        One bond order per ligand.

    Returns
    -------
    bool
        Whether the reconstruction and the metric both return the state intact.
    """
    smiles, electrons = probe_smiles(symbol, diag, orders)
    scored = composition(smiles)
    atoms = Counter({symbol: 1})
    atoms["F"] += len(orders)
    return scored is not None and scored[1] == atoms and scored[2] == electrons


def _build_table() -> np.ndarray:
    """Enumerate every local state against the reconstruction and cache the result."""
    table = np.zeros((len(ELEM_LIST), MAX_DIAG + 1, MAX_BETA + 1), dtype=bool)
    table[0, 0, 0] = True
    for z, symbol in enumerate(ELEM_LIST[1:], start=1):
        for diag in range(MAX_DIAG + 1):
            for beta in range(MAX_BETA + 1):
                table[z, diag, beta] = all(
                    _probe(symbol, diag, orders) for orders in _partitions(beta)
                )
    # ``np.save`` appends the extension itself, so the temporary already carries it.
    tmp = f"{_TABLE_PATH}.{os.getpid()}.npy"
    np.save(tmp, table)
    os.replace(tmp, _TABLE_PATH)
    return table


def local_table() -> np.ndarray:
    """Return the per-atom validity table, enumerating and caching it on first use.

    Returns
    -------
    np.ndarray
        Boolean ``(len(ELEM_LIST), MAX_DIAG + 1, MAX_BETA + 1)`` array; entry
        ``[z, d, b]`` is True when element ``z`` may carry ``d`` lone-pair
        electrons and ``b`` bonding pairs.  Row 0 is the padding element, whose
        only admissible state is the all-zero one padded atoms hold -- so padding
        never blocks the stop move.
    """
    global _TABLE
    if _TABLE is None:
        _TABLE = np.load(_TABLE_PATH) if os.path.exists(_TABLE_PATH) else _build_table()
    return _TABLE


def apply_move(x: np.ndarray, kind: int, i: int, j: int, alphabet: Alphabet = ARROWS) -> None:
    """Apply one move to the bond--electron matrix ``x``, in place.

    Parameters
    ----------
    x : np.ndarray
        Symmetric ``(N, N)`` bond--electron matrix, modified in place.
    kind : int
        A move type of ``alphabet``.
    i, j : int
        The move's two atoms.
    alphabet : Alphabet
        The alphabet ``kind`` belongs to.
    """
    x[i, i] += alphabet.dii[kind]
    x[j, j] += alphabet.djj[kind]
    x[i, j] += alphabet.dij[kind]
    x[j, i] += alphabet.dij[kind]


def local_state(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-atom ``(lone-pair electrons, bonding pairs)`` of ``x``."""
    diag = np.rint(np.diagonal(x)).astype(np.int64)
    return diag, np.rint(x.sum(1)).astype(np.int64) - diag


def in_sector(x: np.ndarray, atom_ids: np.ndarray) -> bool:
    """Is every atom of ``x`` in a local state the reconstruction accepts?

    Together with the range checks of :func:`admissible` this is the whole
    membership test for the physical sector.  The global electron count needs no
    test at all: it is an invariant of the move alphabet, not a condition on the
    state.
    """
    diag, beta = local_state(x)
    if diag.max() > MAX_DIAG or beta.max() > MAX_BETA:
        return False
    return bool(local_table()[atom_ids, diag, beta].all())


def admissible(
    x: np.ndarray, diag: np.ndarray, beta: np.ndarray, kind: int, i: int, j: int, alphabet: Alphabet = ARROWS
) -> bool:
    """Would the move keep the three entries it touches inside their ranges?

    This is the same predicate :func:`move_mask` applies on the device, written for
    one move at a time, so the states the bridge walks through and the states the
    sampler may reach are decided by one rule.
    A move that leaves ``x[i, j]`` unchanged passes its bond test, which is how a
    move on the diagonal escapes a bond test on a lone-pair entry.

    Parameters
    ----------
    x : np.ndarray
        The running ``(N, N)`` matrix.
    diag, beta : np.ndarray
        Its per-atom lone-pair electron and bonding-pair counts, kept alongside so
        the test costs O(1).
    kind, i, j : int
        The move.
    alphabet : Alphabet
        The alphabet ``kind`` belongs to.
    """
    dii, djj, dij = alphabet.dii[kind], alphabet.djj[kind], alphabet.dij[kind]
    return (
        0 <= diag[i] + dii <= MAX_DIAG
        and 0 <= diag[j] + djj <= MAX_DIAG
        and (dij == 0 or 0 <= x[i, j] + dij <= MAX_BOND)
        and 0 <= beta[i] + dij <= MAX_BETA
        and 0 <= beta[j] + dij <= MAX_BETA
    )


def pair_moves(reactant_be: np.ndarray, product_be: np.ndarray) -> list[tuple] | None:
    """The step's electron-pair curly arrows, rewritten as moves of this alphabet.

    :func:`chem.electron_arrows` factors a conserving redistribution into arrows
    of three kinds; the third, a bond-to-bond migration, is not in this alphabet
    -- deliberately, so that every move is indexed by an atom *pair* and the head
    stays a dense tensor -- and is expanded into the two moves it equals: the bond
    breaks onto the shared atom, and that atom's new lone pair forms the receiving
    bond.
    """
    arrows = searched_arrows(reactant_be, product_be)
    if arrows is None:
        return None
    moves: list[tuple] = []
    for si, sj, ti, tj in arrows:
        if si == sj:
            moves.append((LONE_TO_BOND, si, ti))
        elif ti == tj:
            moves.append((BOND_TO_LONE, si + sj - ti, ti))
        else:
            shared = ti if ti in (si, sj) else tj
            moves.append((BOND_TO_LONE, si + sj - shared, shared))
            moves.append((LONE_TO_BOND, shared, ti + tj - shared))
    return moves


def radical_moves(changes) -> list[tuple] | None:
    """The single-electron move of a step whose diagonal changes by an odd amount.

    A step of odd parity is written only when it is a single bond breaking
    homolytically or two radicals combining, which is one move.  On this dataset
    that covers most such steps, mainly palladium--phosphorus bonds; the rest
    return None and give no training target.
    """
    if len(changes.bonds) != 1 or len(changes.lone) != 2:
        return None
    i, j, bond_delta = changes.bonds[0]
    (u, du), (v, dv) = changes.lone
    if {u, v} != {i, j} or du != dv or du * bond_delta != -2:
        return None
    return [(HOMOLYSIS if bond_delta < 0 else COLLIGATION, i, j)]


def _diagonal(moves) -> Counter:
    """Change of every diagonal entry that a multiset of moves makes, zeros dropped."""
    lone = Counter()
    for kind, i, j in moves:
        lone[i] += DII[kind]
        lone[j] += DJJ[kind]
    return Counter({a: d for a, d in lone.items() if d})


def half_arrow_moves(changes) -> list[tuple] | None:
    """The single-electron moves of a step, read the way a chemist reads half-arrows.

    A bond whose order drops by ``d`` is broken by ``d`` homolyses, and a bond
    whose order rises by ``d`` is made by ``d`` colligations: two half-arrows
    leaving one bond, or two reaching one bond.  A hydrogen abstraction is then
    one homolysis and one colligation.  The reading holds only when these moves
    change every diagonal entry exactly as the step does.
    """
    moves = [(HOMOLYSIS if d < 0 else COLLIGATION, i, j) for i, j, d in changes.bonds for _ in range(abs(d) // 2)]
    return moves if _diagonal(moves) == Counter(dict(changes.lone)) else None


def odd_moves(reactant_be: np.ndarray, product_be: np.ndarray, changes, largest: int = 4) -> list[tuple] | None:
    """The moves of a step whose diagonal changes by an odd amount.

    Such a step is first read entirely by half-arrows (:func:`half_arrow_moves`),
    which covers single homolyses and colligations, hydrogen abstractions,
    radical additions and several metal--ligand bonds changing at once.  A step
    that also moves an electron pair has no such reading.  Then the smallest set
    of single-electron moves on its changed bonds (at most ``largest``) that
    leaves every diagonal change even is split off, and the remainder is
    factorised into pair moves (:func:`pair_moves`).

    Returns
    -------
    list of (kind, i, j) or None
        The unordered moves, or None when no such split factorises.
    """
    whole = half_arrow_moves(changes)
    candidates = [(HOMOLYSIS if d < 0 else COLLIGATION, i, j) for i, j, d in changes.bonds]
    lone = Counter(dict(changes.lone))
    even = (list(s) for size in range(1, largest + 1) for s in combinations(candidates, size)
            for diag in [_diagonal(s)] if all((lone[a] - diag[a]) % 2 == 0 for a in set(lone) | set(diag)))
    splits = (s + rest for s in even for rest in [pair_moves(_applied(reactant_be, s), product_be)] if rest is not None)
    return whole if whole is not None else next(splits, None)


def _applied(x: np.ndarray, moves: list[tuple]) -> np.ndarray:
    """A copy of ``x`` with ``moves`` applied."""
    out = x.copy()
    for move in moves:
        apply_move(out, *move)
    return out


def order_moves(reactant_be: np.ndarray, moves: list[tuple], alphabet: Alphabet = ARROWS) -> list[tuple] | None:
    """Order ``moves`` so that every prefix of the path is a representable matrix.

    A step's moves are a multiset, not a sequence: the product is their sum
    whatever order they are applied in.  Not every order is usable, though, since
    an intermediate matrix may carry no negative entry and no bond order the
    parser cannot write, so this greedily takes any move that is admissible at the
    running state.  Greedy suffices because a move blocked now stays available:
    nothing another move of the same step does can consume its source.  A
    sequence whose every prefix is already admissible comes back unchanged.

    Returns
    -------
    list of (kind, i, j) or None
        The reordered moves, or None when no admissible order exists.
    """
    x = reactant_be.copy()
    diag, beta = local_state(x)
    remaining = list(moves)
    ordered: list[tuple] = []
    while remaining:
        usable = next(
            (p for p, move in enumerate(remaining) if admissible(x, diag, beta, *move, alphabet)), None
        )
        if usable is None:
            return None
        kind, i, j = remaining.pop(usable)
        apply_move(x, kind, i, j, alphabet)
        diag[i] += alphabet.dii[kind]
        diag[j] += alphabet.djj[kind]
        beta[i] += alphabet.dij[kind]
        beta[j] += alphabet.dij[kind]
        ordered.append((kind, i, j))
    return ordered


def increments(moves) -> list[tuple]:
    """The events of :data:`INCREMENTS` that make up each move of a path, move by move.

    A move changes ``x[i, i]`` by ``DII``, ``x[j, j]`` by ``DJJ`` and the bond
    ``i-j`` by ``DIJ``, and each unit of these changes is one event.  The events of
    a move take its decreases first and its increases after, so every entry runs
    monotonically from its value before the move to its value after it, and every
    prefix of the events is admissible wherever the path of moves is.  The events
    of a path of ``M`` moves are ``3 M``, and they end at the same product.

    Parameters
    ----------
    moves : iterable of (kind, i, j)
        A path of moves of :data:`ARROWS`.

    Returns
    -------
    list of (kind, i, j)
        The path of events of :data:`INCREMENTS`, a bond event on ``(min, max)``
        of its atoms and a lone-pair event on ``(a, a)``.
    """
    events: list[tuple] = []
    for kind, i, j in moves:
        changes = sorted(((DII[kind], (LONE_UP, LONE_DOWN), i, i), (DJJ[kind], (LONE_UP, LONE_DOWN), j, j),
                          (DIJ[kind], (BOND_UP, BOND_DOWN), min(i, j), max(i, j))), key=lambda c: c[0])
        events += [(types[delta < 0], a, b) for delta, types, a, b in changes for _ in range(abs(delta))]
    return events


#: How a cached ``(M, 3)`` path of moves is written in each alphabet of :data:`ALPHABETS`.
WRITERS = {
    "arrows": lambda moves: moves,
    "increments": lambda moves: np.array(increments(moves), dtype=np.int16).reshape(-1, 3),
}


def decompose(
    atom_ids: np.ndarray, reactant_be: np.ndarray, product_be: np.ndarray
) -> list[tuple] | None:
    """Write a step as an ordered sequence of moves from the alphabet.

    This is the bridge preprocessing.  It is deterministic per step, so it is
    computed once and cached with the rest of the featurisation.  A step is
    returned only when the whole path is usable as a training target: every prefix
    admissible, and the product itself a state the chain is allowed to stop in.

    Parameters
    ----------
    atom_ids : np.ndarray
        ``(N,)`` element indices into :data:`chem.ELEM_LIST`.
    reactant_be, product_be : np.ndarray
        Symmetric bond--electron matrices over the same atom indexing.

    Returns
    -------
    list of (kind, i, j) or None
        The ordered moves -- empty for a terminating step, whose product *is* its
        reactant -- or None when the step is not expressible.
    """
    if not in_sector(product_be, atom_ids):
        return None
    changes = extract_changes(reactant_be, product_be)
    if changes.is_empty():
        return []
    moves = (
        odd_moves(reactant_be, product_be, changes)
        if any(delta % 2 for _, delta in changes.lone)
        else pair_moves(reactant_be, product_be)
    )
    return None if moves is None else order_moves(reactant_be, moves)
