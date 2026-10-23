#!/usr/bin/env python3
"""Curated-v2 fused pi-pi/cation-pi layers through the shared chemical runner."""
from rin_framework.chemical_trajectory import main
from rin_framework.layers import AROMATIC_LAYERS

if __name__ == '__main__':
    raise SystemExit(main(default_layers=AROMATIC_LAYERS))
