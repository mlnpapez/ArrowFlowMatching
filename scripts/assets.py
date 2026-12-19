"""The figure of the README, drawn as SVG from the small design system below.

    python -m scripts.assets           # write assets/graphical_abstract.svg
    python -m scripts.assets --png     # also render a PNG of it, to look at

Nothing here touches a checkpoint or the data; it is drawing only, and it runs
anywhere in a second.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"

# ---------------------------------------------------------------------------
# Design system
# ---------------------------------------------------------------------------

#: Ink, the three greys, and the two surfaces every panel is built from.
INK = "#0F172A"
MUTED = "#64748B"
FAINT = "#94A3B8"
LINE = "#E2E8F0"
SURFACE = "#F8FAFC"
PAPER = "#FFFFFF"

#: One hue per idea, each with a tint for fills: the moves are indigo, what is
#: conserved or allowed is teal, the stop rule is amber, what is refused is rose.
INDIGO, INDIGO_TINT = "#4F46E5", "#EEF2FF"
TEAL, TEAL_TINT = "#0D9488", "#ECFEF9"
AMBER, AMBER_TINT = "#D97706", "#FFF7ED"
ROSE, ROSE_TINT = "#E11D48", "#FFF1F2"
CYAN, CYAN_TINT = "#0891B2", "#ECFEFF"

FONT = "Inter, 'Segoe UI', 'Helvetica Neue', Helvetica, Arial, sans-serif"
MONO = "'JetBrains Mono', 'SF Mono', Menlo, Consolas, 'Courier New', monospace"

#: Fill and stroke of an atom bubble, by element.
ELEMENTS = {
    "O": (ROSE_TINT, ROSE),
    "Br": (AMBER_TINT, AMBER),
    "C": (SURFACE, MUTED),
    "H": (PAPER, FAINT),
}


def esc(body: str) -> str:
    """XML-escape the characters a label may carry."""
    return body.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, body, size=13, weight=400, fill=INK, anchor="start", family=FONT):
    """One line of text, positioned on its baseline."""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{esc(body)}</text>')


def rect(x, y, w, h, r=0, fill="none", stroke=None, width=1.0):
    """A rectangle, rounded by ``r``."""
    edge = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ""
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" '
            f'rx="{r}" fill="{fill}"{edge}/>')


def line(x1, y1, x2, y2, stroke=LINE, width=1.0):
    """A straight segment with round caps."""
    return (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{stroke}" stroke-width="{width}" stroke-linecap="round"/>')


def circle(cx, cy, r, fill="none", stroke=None, width=1.0):
    """A circle."""
    edge = f' stroke="{stroke}" stroke-width="{width}"' if stroke else ""
    return f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r:.1f}" fill="{fill}"{edge}/>'


def path(d, fill="none", stroke=INK, width=2.0):
    """A path with round caps and joins."""
    return (f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" '
            f'stroke-linecap="round" stroke-linejoin="round"/>')


def polygon(points, fill=INK):
    """A filled polygon from ``(x, y)`` pairs."""
    body = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polygon points="{body}" fill="{fill}"/>'


def wrap(body: str, width: float, size: float) -> list[str]:
    """Greedily break ``body`` into lines no wider than ``width`` at ``size``.

    Only a plain space breaks a line, so a no-break space (``\u00a0``) keeps two
    words on one line and spares the reader a last line holding one short word.
    """
    per = size * 0.515
    lines, current = [], ""
    for word in body.split(" "):
        trial = f"{current} {word}".strip()
        if len(trial) * per <= width:
            current = trial
        else:
            lines.append(current)
            current = word
    return [*lines, current] if current else lines


def paragraph(x, y, body, width, size=12.5, fill=MUTED, leading=17.5, weight=400):
    """A wrapped block of text, top line on baseline ``y``."""
    return [text(x, y + i * leading, part, size, weight, fill)
            for i, part in enumerate(wrap(body, width, size))]


def chip(x, y, label, fill, stroke, colour, size=12, height=24, pad=12, weight=650):
    """A pill with a label, returned with the width it took."""
    width = len(label) * size * 0.56 + 2 * pad
    body = [rect(x, y, width, height, height / 2, fill, stroke, 1.1),
            text(x + width / 2, y + height * 0.69, label, size, weight, colour, "middle")]
    return body, width


#: The padding every panel keeps on all sides.  The title, the body and the accent
#: all start on it, so a panel has one left edge and equal margins.
PAD = 26


def card(x, y, w, h, title, accent=INDIGO, radius=18, size=16.5):
    """A panel with a colour bar over its title, both on the panel's left edge."""
    return [rect(x, y, w, h, radius, PAPER, LINE, 1.3),
            rect(x + PAD, y + 20, 22, 4, 2, accent),
            text(x + PAD, y + 46, title, size, 700, INK)]


# ---------------------------------------------------------------------------
# Chemistry glyphs
# ---------------------------------------------------------------------------


def bond(x1, y1, x2, y2, order=1, gap=19, stroke=MUTED, width=2.4):
    """A bond between two atom centres, clipped to the bubbles."""
    span = math.hypot(x2 - x1, y2 - y1)
    ux, uy = (x2 - x1) / span, (y2 - y1) / span
    ax, ay = x1 + ux * gap, y1 + uy * gap
    bx, by = x2 - ux * gap, y2 - uy * gap
    if order == 1:
        return [line(ax, ay, bx, by, stroke, width)]
    px, py = -uy * 3.2, ux * 3.2
    return [line(ax + px, ay + py, bx + px, by + py, stroke, width),
            line(ax - px, ay - py, bx - px, by - py, stroke, width)]


def curly(p0, p1, bow, colour=INDIGO, width=2.8, head=10):
    """A curly arrow from ``p0`` to ``p1``, bowed to the left of its direction.

    The bow is taken along the normal of the straight path, so an arrow reads the
    same whichever way round the drawing it runs.  A negative bow curves the
    other way.
    """
    (x0, y0), (x1, y1) = p0, p1
    dx, dy = x1 - x0, y1 - y0
    span = math.hypot(dx, dy) or 1.0
    nx, ny = -dy / span, dx / span
    c1 = (x0 + dx * 0.25 + nx * bow, y0 + dy * 0.25 + ny * bow)
    c2 = (x0 + dx * 0.75 + nx * bow, y0 + dy * 0.75 + ny * bow)
    stem = path(f"M {x0:.1f} {y0:.1f} C {c1[0]:.1f} {c1[1]:.1f}, "
                f"{c2[0]:.1f} {c2[1]:.1f}, {x1:.1f} {y1:.1f}", "none", colour, width)
    # The head sits on the end of the stem and reaches past it, so a thick stroke
    # ends inside the triangle and no cap shows through it.
    tail = math.hypot(x1 - c2[0], y1 - c2[1]) or 1.0
    ux, uy = (x1 - c2[0]) / tail, (y1 - c2[1]) / tail
    tip = (x1 + ux * head * 0.82, y1 + uy * head * 0.82)
    left = (x1 - uy * head * 0.42, y1 + ux * head * 0.42)
    right = (x1 + uy * head * 0.42, y1 - ux * head * 0.42)
    return [stem, polygon([tip, left, right], colour)]




def matrix(x, y, labels, diag, bonds, ringed=(), cell=34):
    """The bond--electron matrix of a state, with some cells ringed.

    Parameters
    ----------
    x, y : float
        Top-left corner of the grid itself, headers sit outside it.
    labels : list of str
        Atom labels, in the order the matrix indexes them.
    diag : list of int
        Lone-pair electrons, the diagonal.
    bonds : dict
        ``(i, j) -> order`` for the off-diagonal, each given once.
    ringed : iterable
        Cells a move touches, drawn with an indigo ring.
    cell : float
        Side of one cell.
    """
    n = len(labels)
    body = [rect(x, y, cell * n, cell * n, 10, SURFACE, LINE, 1.2)]
    for i, label in enumerate(labels):
        body.append(text(x + cell * (i + 0.5), y - 10, label, 11.5, 700, FAINT, "middle"))
        body.append(text(x - 11, y + cell * (i + 0.5) + 4, label, 11.5, 700, FAINT, "middle"))
    for i in range(1, n):
        body.append(line(x, y + cell * i, x + cell * n, y + cell * i, LINE, 1))
        body.append(line(x + cell * i, y, x + cell * i, y + cell * n, LINE, 1))
    full = dict(bonds)
    full.update({(j, i): v for (i, j), v in bonds.items()})
    for i in range(n):
        for j in range(n):
            value = diag[i] if i == j else full.get((i, j), 0)
            cx, cy = x + cell * (j + 0.5), y + cell * (i + 0.5) + 4.5
            shown = str(value) if value else "\u00b7"
            colour = INK if value else FAINT
            weight = 700 if i == j and value else 500
            body.append(text(cx, cy, shown, 13, weight, colour, "middle", MONO))
    for i, j in ringed:
        body.append(rect(x + cell * j + 3, y + cell * i + 3, cell - 6, cell - 6, 7,
                         "none", INDIGO, 2))
    return body


def svg(width, height, body, label):
    """Wrap the drawn elements into a document."""
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" aria-label="{esc(label)}">\n'
            + f'<rect width="{width}" height="{height}" fill="{SURFACE}"/>\n'
            + "\n".join(body) + "\n</svg>\n")


# ---------------------------------------------------------------------------
# The step every figure draws: an E2 elimination, in four moves
# ---------------------------------------------------------------------------

#: Where each atom of the step sits, as an offset from the centre of its state,
#: and how big its bubble is.  The alkoxide's own skeleton is a spectator and
#: stays out of the drawing, though not out of the matrix.
SITES = {
    "O":  (-74, -46, 12),
    "H":  (-18, -18, 9),
    "C1": (-18, 20, 11),
    "C2": (22, 40, 11),
    "Br": (60, 18, 13),
}
ORDER = ["O", "H", "C1", "C2", "Br"]
LABELS = {"O": "O", "H": "H", "C1": "C", "C2": "C", "Br": "Br"}

#: The five states of the trajectory.  Each names its bonds, its lone pairs, its
#: formal charges, the matrix the model holds, the cells the next move touches,
#: and the arrow that leaves it.
STATES = [
    dict(bonds={("H", "C1"): 1, ("C1", "C2"): 1, ("C2", "Br"): 1},
         pairs={"O": [160, 206, 296], "Br": [300, 0, 60]}, charge={"O": "\u2212"},
         diag=[6, 0, 0, 0, 6], cells={(1, 2): 1, (2, 3): 1, (3, 4): 1},
         ringed=[(0, 0), (0, 1), (1, 0)],
         arrow=(("pair", "O", 296), ("edge", "H", 212), -16)),
    dict(bonds={("O", "H"): 1, ("H", "C1"): 1, ("C1", "C2"): 1, ("C2", "Br"): 1},
         pairs={"O": [168, 214], "Br": [300, 0, 60]}, charge={},
         diag=[4, 0, 0, 0, 6], cells={(0, 1): 1, (1, 2): 1, (2, 3): 1, (3, 4): 1},
         ringed=[(1, 1), (2, 2), (1, 2), (2, 1)],
         arrow=(("bond", "H", "C1", 14), ("edge", "C1", 166), 7)),
    dict(bonds={("O", "H"): 1, ("C1", "C2"): 1, ("C2", "Br"): 1},
         pairs={"O": [168, 214], "C1": [222], "Br": [300, 0, 60]}, charge={"C1": "\u2212"},
         diag=[4, 0, 2, 0, 6], cells={(0, 1): 1, (2, 3): 1, (3, 4): 1},
         ringed=[(2, 2), (3, 3), (2, 3), (3, 2)],
         arrow=(("pair", "C1", 222), ("bond", "C1", "C2", -16), -18)),
    dict(bonds={("O", "H"): 1, ("C1", "C2"): 2, ("C2", "Br"): 1},
         pairs={"O": [168, 214], "Br": [300, 0, 60]}, charge={},
         diag=[4, 0, 0, 0, 6], cells={(0, 1): 1, (2, 3): 2, (3, 4): 1},
         ringed=[(3, 3), (4, 4), (3, 4), (4, 3)],
         arrow=(("bond", "C2", "Br", -14), ("edge", "Br", 258), -13)),
    dict(bonds={("O", "H"): 1, ("C1", "C2"): 2},
         pairs={"O": [168, 214], "Br": [0, 90, 180, 270]}, charge={"Br": "\u2212"},
         diag=[4, 0, 0, 0, 8], cells={(0, 1): 1, (2, 3): 2},
         ringed=[], arrow=None),
]

#: The move between one state and the next, as the head shows it.
MOVES = [("lone \u2192 bond", "O\u2192H", "(\u22122,  0, +1)"),
         ("bond \u2192 lone", "H\u2192C", "( 0, +2, \u22121)"),
         ("lone \u2192 bond", "C\u2192C", "(\u22122,  0, +1)"),
         ("bond \u2192 lone", "C\u2192Br", "( 0, +2, \u22121)")]

#: The whole alphabet, for the panel that lists it.
ALPHABET = [("lone \u2192 bond", ("\u22122", "0", "+1"), INDIGO),
            ("bond \u2192 lone", ("0", "+2", "\u22121"), INDIGO),
            ("homolysis", ("+1", "+1", "\u22121"), CYAN),
            ("colligation", ("\u22121", "\u22121", "+1"), CYAN)]


def triple(right, y, values, size=10.5, fill=MUTED, cell=20):
    """One row of increments, each number right-aligned in its own cell.

    The cells are set by position, so the numbers, the commas and the brackets
    line up down the panel whichever font the reader's machine has.
    """
    width = 6 + 3 * (cell + 5)
    x = right - width
    body = [text(x, y, "(", size, 500, fill)]
    edge = x + 6
    for i, value in enumerate(values):
        edge += cell
        body.append(text(edge, y, value, size, 500, fill, "end", MONO))
        body.append(text(edge + 1, y, "," if i < 2 else ")", size, 500, fill))
        edge += 5
    return body


def seat(cx, cy, key, angle, pad):
    """A point ``pad`` outside the bubble of ``key``, in the given direction."""
    dx, dy, r = SITES[key]
    rad = math.radians(angle)
    return (cx + dx + (r + pad) * math.cos(rad), cy + dy + (r + pad) * math.sin(rad))


def anchor(cx, cy, spec):
    """Resolve one end of a curly arrow to a point.

    ``("pair", atom, angle)`` and ``("edge", atom, angle)`` sit clear of a bubble,
    the first where a lone pair is drawn and the second where one is about to be.
    ``("bond", a, b, off)`` sits beside the line between two atoms, pushed ``off``
    along its normal, so the arrowhead never lands on the bond itself.
    """
    if spec[0] == "toward":
        ax, ay, _ = SITES[spec[1]]
        bx, by, _ = SITES[spec[2]]
        span = math.hypot(bx - ax, by - ay) or 1.0
        nx, ny = -(by - ay) / span, (bx - ax) / span
        return (cx + ax + (bx - ax) * spec[3] + nx * spec[4],
                cy + ay + (by - ay) * spec[3] + ny * spec[4])
    if spec[0] == "bond":
        ax, ay, _ = SITES[spec[1]]
        bx, by, _ = SITES[spec[2]]
        span = math.hypot(bx - ax, by - ay) or 1.0
        nx, ny = -(by - ay) / span, (bx - ax) / span
        return (cx + (ax + bx) / 2 + nx * spec[3], cy + (ay + by) / 2 + ny * spec[3])
    return seat(cx, cy, spec[1], spec[2], 13)


def lone_pairs(cx, cy, key, angles, colour=INDIGO):
    """The lone pairs of one atom, two dots a pair, seated at the given angles."""
    dx, dy, r = SITES[key]
    body = []
    for angle in angles:
        rad = math.radians(angle)
        px, py = cx + dx + (r + 7) * math.cos(rad), cy + dy + (r + 7) * math.sin(rad)
        ox, oy = -math.sin(rad) * 3.4, math.cos(rad) * 3.4
        body += [circle(px + ox, py + oy, 1.9, colour), circle(px - ox, py - oy, 1.9, colour)]
    return body


def state_drawing(cx, cy, state):
    """One state of the trajectory, with the arrow that leaves it."""
    body = []
    for (a, b), order in state["bonds"].items():
        ax, ay, ar = SITES[a]
        bx, by, br = SITES[b]
        body += bond(cx + ax, cy + ay, cx + bx, cy + by, order, ar + 2, MUTED, 2.2)
    for key in ORDER:
        dx, dy, r = SITES[key]
        fill, stroke = ELEMENTS[LABELS[key]]
        body += [circle(cx + dx, cy + dy, r, fill, stroke, 1.8),
                 text(cx + dx, cy + dy + 4.4, LABELS[key], 12.5, 700, INK, "middle")]
        body += lone_pairs(cx, cy, key, state["pairs"].get(key, ()))
        if key in state["charge"]:
            body += [circle(cx + dx + r * 0.82, cy + dy - r * 0.82, 7.5, PAPER, stroke, 1.4),
                     text(cx + dx + r * 0.82, cy + dy - r * 0.82 + 3.6, state["charge"][key],
                          11, 700, stroke, "middle")]
    if state["arrow"]:
        start, end, lift = state["arrow"]
        body += curly(anchor(cx, cy, start), anchor(cx, cy, end), lift, INDIGO, 2.6, 9)
    return body


# ---------------------------------------------------------------------------
# Figure 1: the graphical abstract
# ---------------------------------------------------------------------------

def abstract() -> str:
    """The README's opening figure, the step as arrows and as matrices, and what it buys."""
    w, h = 1200, 742
    centres = [48 + 1104 * (i + 0.5) / 5 for i in range(5)]
    cell = 24
    body = [text(48, 52, "Arrow Flow Matching", 32, 800, INK)]
    body += [text(48, 78, "A reaction step written as a chain of curly arrows, with conservation "
                  "and validity by construction.", 14.5, 400, MUTED)]
    body += [text(1152, 52, "An E2 elimination, in four moves.", 13, 600, MUTED, "end")]

    # --- the step, in the two notations
    body += card(48, 100, 1104, 432, "One step, as arrows and as matrices.", INDIGO, size=15.5)
    body += paragraph(74, 170, "One curly arrow per move. Every move is a type and an ordered pair "
                      "of atoms, so the whole alphabet is four types wide.", 1010, 12, MUTED)
    for i, cx in enumerate(centres):
        body += state_drawing(cx, 258, STATES[i])
    done, _ = chip(centres[4] - 32, 172, "stop  \u2713", TEAL_TINT, TEAL, TEAL, 11.5, 21, 9)
    body += done

    body += paragraph(74, 328, "The same four moves on the bond\u2013electron matrix. The diagonal "
                      "counts lone-pair electrons, the rest bond orders, and each move changes the "
                      "three ringed cells.", 1010, 12, MUTED)
    for i, cx in enumerate(centres):
        state = STATES[i]
        body += matrix(cx - cell * 2.5, 352, [LABELS[k] for k in ORDER], state["diag"],
                       state["cells"], state["ringed"], cell)
        role = {0: "  reactant", 4: "  product"}.get(i, "")
        body += [text(cx, 486, f"x{i}", 12.5, 700, INK, "middle", MONO)]
        body += [text(cx + 12, 486, role, 10.5, 600, FAINT)]
        pill, _ = chip(cx - 40, 496, "N(x) = 18", TEAL_TINT, TEAL, TEAL, 10.5, 20, 9)
        body += pill
    for i, (name, pair, increments) in enumerate(MOVES):
        # The row labels sit left of each grid, so an arrow is centred on the gap
        # the two grids leave, not on the gap between the two state centres.
        mx = (centres[i] + cell * 2.5 + centres[i + 1] - cell * 2.5 - 14) / 2
        body += curly((mx - 24, 400), (mx + 24, 400), 0, FAINT, 2, 8)
        body += [text(mx, 380, name, 10.5, 700, INDIGO, "middle"),
                 text(mx, 422, pair, 10, 600, MUTED, "middle"),
                 text(mx, 437, increments, 9.5, 500, FAINT, "middle", MONO)]

    # --- what the alphabet buys
    body += card(48, 550, 262, 172, "The alphabet is four moves.", INDIGO, size=13.5)
    for i, (name, increments, colour) in enumerate(ALPHABET):
        y = 620 + i * 19
        body += [text(48 + PAD, y, name, 11.5, 700, colour)]
        body += triple(48 + 262 - PAD, y, increments)
    body += paragraph(48 + PAD, 710, "Each move is undone by another.", 262 - 2 * PAD, 10.5, FAINT, 13)

    body += card(330, 550, 262, 172, "Every move cancels in electrons.", TEAL, size=13.5)
    body += [rect(330 + PAD, 612, 262 - 2 * PAD, 38, 10, TEAL_TINT),
             text(330 + 131, 636, "\u03b4ii + \u03b4jj + 2\u03b4ij = 0", 14.5, 700, TEAL, "middle", MONO)]
    body += paragraph(330 + PAD, 670, "The three cells a move changes cancel, so the electron "
                      "count of a state never moves. Heavy atoms and protons follow.",
                      262 - 2 * PAD, 11, MUTED, 14)

    body += card(612, 550, 262, 172, "A chain stops only at a molecule.", AMBER, size=13.5)
    body += paragraph(612 + PAD, 620, "An atom may stop with the lone pairs and bonds that 9,580 "
                      "enumerated (element, lone pairs, bonds) triples allow. Until every atom "
                      "does, the stop class carries no probability at\u00a0all.", 262 - 2 * PAD, 11,
                      MUTED, 14)

    body += card(894, 550, 258, 172, "Measured on the test split.", ROSE, size=13.5)
    for i, (label, value) in enumerate([("validity", "1.0000"), ("electron conservation", "1.0000"),
                                        ("heavy-atom conservation", "1.0000"),
                                        ("proton conservation", "1.0000")]):
        y = 620 + i * 19
        body += [text(894 + PAD, y, label, 10.5, 500, MUTED),
                 text(894 + 258 - PAD, y, value, 11, 700, TEAL, "end", MONO)]

    return svg(w, h, body, "Arrow Flow Matching. One elementary step written as four curly arrows "
               "and as the four bond-electron matrices they move through, with the four-move "
               "alphabet, the identity that conserves electrons, the rule that guards stopping, "
               "and the measured guarantees.")


def render(name: str) -> None:
    """Rasterise one written figure, so that it can be looked at."""
    from reportlab.graphics import renderPM
    from svglib.svglib import svg2rlg

    renderPM.drawToFile(svg2rlg(str(ASSETS / f"{name}.svg")), str(ASSETS / f"{name}.png"),
                        fmt="PNG", dpi=144)
    print(f"  rendered {ASSETS / f'{name}.png'}")


def main(args: list[str]) -> None:
    """Write the figure, and rasterise it when asked."""
    (ASSETS / "graphical_abstract.svg").write_text(abstract())
    print(f"wrote {ASSETS / 'graphical_abstract.svg'}")
    if "--png" in args:
        render("graphical_abstract")


if __name__ == "__main__":
    main(sys.argv[1:])
