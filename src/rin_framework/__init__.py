"""Reproducible, copy-aware residue contact calculations."""

from .contacts import CA_CUTOFF_ANGSTROM, SEQUENCE_EXCLUSION, Contacts, compute_ca_contacts

__version__ = "0.19.0"
__all__ = ["CA_CUTOFF_ANGSTROM", "SEQUENCE_EXCLUSION", "Contacts", "compute_ca_contacts"]
