"""CUDA contact backend; imported only when explicitly requested."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .contacts import CA_CUTOFF_ANGSTROM, SEQUENCE_EXCLUSION, validate_contact_mode

_MAX_GRID_CELLS = 2_000_000
_SOURCE = r'''
extern "C" __global__ void search_contacts(
    const double* xyz, const int* resid, const int* copy, int n,
    const int* cell, const int* starts, const int* ends, const int* order,
    int nx, int ny, int nz, double cutoff2, int exclusion, int mode, int write,
    int* counts, const long long* offsets, int* pairs, double* distances) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int found=0;
    long long offset=write ? offsets[i] : 0;
    int ix=cell[3*i], iy=cell[3*i+1], iz=cell[3*i+2];
    for (int dx=-1; dx<=1; ++dx) {
        int cx=ix+dx; if (cx<0 || cx>=nx) continue;
        for (int dy=-1; dy<=1; ++dy) {
            int cy=iy+dy; if (cy<0 || cy>=ny) continue;
            for (int dz=-1; dz<=1; ++dz) {
                int cz=iz+dz; if (cz<0 || cz>=nz) continue;
                int key=(cx*ny+cy)*nz+cz;
                int start=starts[key]; if (start<0) continue;
                for (int k=start; k<ends[key]; ++k) {
                    int j=order[k];
                    if (j<=i) continue;
                    bool intra=copy[i]==copy[j];
                    if ((mode==1 && !intra) || (mode==2 && intra)) continue;
                    if (copy[i]==copy[j] && abs(resid[i]-resid[j])<=exclusion) continue;
                    double x=xyz[3*i]-xyz[3*j];
                    double y=xyz[3*i+1]-xyz[3*j+1];
                    double z=xyz[3*i+2]-xyz[3*j+2];
                    double d2=(x*x+y*y)+z*z;
                    if (d2<=cutoff2) {
                        if (write) {
                            long long p=offset+found;
                            pairs[2*p]=i; pairs[2*p+1]=j; distances[p]=sqrt(d2);
                        }
                        ++found;
                    }
                }
            }
        }
    }
    if (!write) counts[i]=found;
}
'''


def _host_grid(xyz):
    # Enlarge only the candidate grid to guard floating-point cell boundaries.
    # The actual contact threshold remains unchanged.
    with np.errstate(over="ignore", invalid="ignore"):
        scaled = np.floor((xyz-xyz.min(axis=0))/(CA_CUTOFF_ANGSTROM*(1+1e-12)))
    if not np.isfinite(scaled).all() or np.any(scaled > np.iinfo(np.int32).max-1):
        raise ValueError("Coordinate extent exceeds CUDA grid indexing capacity")
    dims = tuple(int(x)+1 for x in scaled.max(axis=0))
    nx, ny, nz = dims
    cells = nx*ny*nz
    if cells > _MAX_GRID_CELLS:
        raise ValueError(f"CUDA grid needs {cells} cells (limit {_MAX_GRID_CELLS}); choose backend='cpu'")
    cell = scaled.astype(np.int32)
    keys = (cell[:, 0]*ny+cell[:, 1])*nz+cell[:, 2]
    order = np.argsort(keys, kind="stable").astype(np.int32)
    ordered = keys[order]
    first = np.r_[0, np.flatnonzero(np.diff(ordered))+1]
    starts = np.full(cells, -1, dtype=np.int32)
    ends = np.zeros(cells, dtype=np.int32)
    starts[ordered[first]] = first
    ends[ordered[first]] = np.r_[first[1:], len(xyz)]
    return (cell, starts, ends, order), dims


@lru_cache(maxsize=1)
def _runtime():
    try:
        import cupy as cp
    except ImportError as error:
        raise ImportError("The CUDA backend requires CuPy in the selected Python environment") from error
    kernel = cp.RawKernel(_SOURCE, "search_contacts", backend="nvrtc",
                          options=("--std=c++17", "--fmad=false"))
    return cp, kernel


def find_pairs(xyz, resids, subunits, *, contact_mode="both"):
    validate_contact_mode(contact_mode)
    grid, dims = _host_grid(xyz)
    cp, kernel = _runtime()
    device = [cp.asarray(a) for a in (xyz, resids, subunits, *grid)]
    n = len(xyz)
    counts = cp.empty(n, dtype=cp.int32)
    dummy_offsets = cp.zeros(1, dtype=cp.int64)
    dummy_pairs = cp.empty(1, dtype=cp.int32)
    dummy_distances = cp.empty(1, dtype=cp.float64)
    x, r, s, cell, starts, ends, order = device
    prefix = (x, r, s, np.int32(n), cell, starts, ends, order, *map(np.int32, dims),
              np.float64(CA_CUTOFF_ANGSTROM**2), np.int32(SEQUENCE_EXCLUSION),
              np.int32({"both": 0, "intra": 1, "inter": 2}[contact_mode]))
    launch = ((n+127)//128,), (128,)
    kernel(*launch, (*prefix, np.int32(0), counts, dummy_offsets, dummy_pairs, dummy_distances))
    cumulative = cp.cumsum(counts, dtype=cp.int64)
    edge_count = int(cumulative[-1].get())
    offsets = cumulative-counts
    pairs = cp.empty((edge_count, 2), dtype=cp.int32)
    distances = cp.empty(edge_count, dtype=cp.float64)
    kernel(*launch, (*prefix, np.int32(1), counts, offsets, pairs, distances))
    # Blocking host transfers provide the public synchronous return contract.
    host_pairs, host_distances = cp.asnumpy(pairs), cp.asnumpy(distances)
    cp.cuda.get_current_stream().synchronize()
    return host_pairs, host_distances
