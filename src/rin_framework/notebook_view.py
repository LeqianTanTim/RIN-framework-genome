"""CA view configured from notebook code, using an existing PyMOL export."""
from html import escape
import hashlib
import json
import re

from .residue_view import render_html_payload
from .viewer.pymol_scene import read_bundle, select_graph


def network_view(bundle_dir, *, vps="all", residues="all", mode="auto",
                 min_occ=0.5, trace=True, height=1100):
    """Return an IPython HTML view; drag to rotate and scroll to zoom.

    Set vps, residues, mode, min_occ and trace here, then rerun the notebook cell
    to change the displayed graph. Mouse rotation/zoom and click inspection stay
    available; selection forms are hidden. Filters affect only presentation.
    No PyMOL installation, network
    access, new files, or trajectory reads are needed. This is a browser viewer,
    not the PyMOL application. Currently accepts CA exports only.
    """
    from IPython.display import HTML

    if isinstance(height, bool) or not isinstance(height, int) or not 600 <= height <= 2400:
        raise ValueError("height must be an integer between 600 and 2400 pixels")
    if not isinstance(trace, bool):
        raise ValueError("trace must be True or False")
    data = read_bundle(bundle_dir)
    if data.get("contact_kind", "ca") != "ca":
        raise ValueError("The notebook viewer currently supports CA exports only")

    # Canonicalize the PyMOL and browser list separators before shared validation.
    def selection_text(value):
        text = str(value).strip()
        return "" if text.lower() == "all" else re.sub(r"[+,，\s]+", " ", text)

    vps, residues = selection_text(vps), selection_text(residues)
    mode = str(mode).strip().lower()
    select_graph(data, vps, residues, mode, min_occ)
    data["dataset_signature"] = hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    data["initial_view"] = dict(vps=vps, residues=residues, mode=mode,
                                threshold=float(min_occ), trace=trace)
    page = render_html_payload(data)
    return HTML(
        '<div class="rin-notebook-view"><iframe title="Interactive CA residue network" '
        'sandbox="allow-scripts allow-downloads" '
        f'style="width:100%;height:{height}px;border:0" '
        f'srcdoc="{escape(page, quote=True)}"></iframe></div>'
    )
