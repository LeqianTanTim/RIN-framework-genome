"""Input profiles and explicit residue selections; downstream reads metadata."""

import re

AAV8_TOPOLOGY = {
    "declared_atom_count": 499_164,
    "n_subunits": 60,
    "protein_atoms_per_subunit": 8_213,
    "residues_per_subunit": 535,
    "ca_per_subunit": 535,
    "residue_min": 204,
    "residue_max": 738,
    "total_ca": 32_100,
    "non_protein_counts": {"NA": 3_312, "CL": 3_072},
}
AAV8_SOURCE_FRAMES = 801
BRANCH_RANGES = {"full_vp3": (204, 738), "common_core": (220, 738)}
PROFILE_CHOICES = ("aav8_960ns", "gro_homomer")


def validate_branch(branch):
    """Keep selection names safe and portable; old preset names remain readable."""
    if not isinstance(branch, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", branch):
        raise ValueError("Branch must start with a letter and contain at most 64 letters, digits, '_' or '-'")
    return branch


def resolve_selection(profile, branch=None, residue_range=None):
    """Return a label and inclusive GRO residue bounds without changing presets."""
    if profile not in PROFILE_CHOICES:
        raise ValueError(f"Unknown input profile: {profile}")
    if residue_range is None:
        if profile != "aav8_960ns":
            raise ValueError("gro_homomer requires an explicit --residue-range START END")
        branch = "full_vp3" if branch is None else validate_branch(branch)
        if branch not in BRANCH_RANGES:
            raise ValueError("Custom branch requires an explicit --residue-range START END")
        bounds = BRANCH_RANGES[branch]
    else:
        if (not isinstance(residue_range, (tuple, list)) or len(residue_range) != 2
                or any(type(value) is not int for value in residue_range)):
            raise ValueError("Residue range must contain two integer bounds")
        lo, hi = residue_range
        if not 0 <= lo <= hi <= 99999:
            raise ValueError("Residue bounds must satisfy 0 <= START <= END <= 99999 for GRO")
        bounds = (lo, hi)
        if branch is None:
            branch = ("full_vp3" if profile == "aav8_960ns" and bounds == BRANCH_RANGES["full_vp3"]
                      else f"resid_{lo}_{hi}")
        branch = validate_branch(branch)
        if branch in BRANCH_RANGES and (profile != "aav8_960ns" or bounds != BRANCH_RANGES[branch]):
            raise ValueError("Preset branch names require their original AAV8 profile and residue range; use a custom branch name")
    return branch, tuple(bounds)
