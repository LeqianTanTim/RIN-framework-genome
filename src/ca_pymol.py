#!/usr/bin/env python3
"""Export a portable PyMOL CA network from validated occupancy and a DCD frame."""
from rin_framework.residue_view import main

if __name__ == '__main__':
    raise SystemExit(main(renderer='pymol'))
