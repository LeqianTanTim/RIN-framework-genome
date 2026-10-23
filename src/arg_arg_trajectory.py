#!/usr/bin/env python3
"""ARG CZ-CZ contact layer through the shared trajectory runner."""
from rin_framework.chemical_trajectory import main

if __name__ == '__main__':
    raise SystemExit(main(default_layers=('arg_arg',)))
