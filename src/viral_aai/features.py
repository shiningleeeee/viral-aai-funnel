import re
import numpy as np

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ORDER)}

# Standard NCBI BLOSUM62 (20x20), divided by 4.0 for roughly unit variance
_BLOSUM62 = np.array([
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0], # A
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3], # R
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3], # N
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3], # D
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1], # C
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2], # Q
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2], # E
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3], # G
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3], # H
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3], # I
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1], # L
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2], # K
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1], # M
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1], # F
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2], # P
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2], # S
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0], # T
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3], # W
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1], # Y
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4], # V
], dtype=np.float32) / 4.0

# 7 standardized physicochemical descriptors per residue:
# [hydrophobicity(KD), volume, polarity, pI, charge_pH7.4, aromatic, hbond_capable]
_RAW_PHY = np.array([
    [ 1.8,  88.6,  8.1,  6.00,  0.0, 0.0, 0.0], # A
    [-4.5, 173.4, 10.5, 10.76,  1.0, 0.0, 1.0], # R
    [-3.5, 114.1, 11.6,  5.41,  0.0, 0.0, 1.0], # N
    [-3.5, 111.1, 13.0,  2.77, -1.0, 0.0, 1.0], # D
    [ 2.5, 108.5,  5.5,  5.07,  0.0, 0.0, 0.0], # C
    [-3.5, 143.8, 10.5,  5.65,  0.0, 0.0, 1.0], # Q
    [-3.5, 138.4, 12.3,  3.22, -1.0, 0.0, 1.0], # E
    [-0.4,  60.1,  9.0,  5.97,  0.0, 0.0, 0.0], # G
    [-3.2, 153.2, 10.4,  7.59,  0.1, 1.0, 1.0], # H
    [ 4.5, 166.7,  5.2,  6.02,  0.0, 0.0, 0.0], # I
    [ 3.8, 166.7,  4.9,  5.98,  0.0, 0.0, 0.0], # L
    [-3.9, 168.6, 11.3,  9.74,  1.0, 0.0, 1.0], # K
    [ 1.9, 162.9,  5.7,  5.74,  0.0, 0.0, 0.0], # M
    [ 2.8, 189.9,  5.2,  5.48,  0.0, 1.0, 0.0], # F
    [-1.6, 112.7,  8.0,  6.30,  0.0, 0.0, 0.0], # P
    [-0.8,  89.0,  9.2,  5.68,  0.0, 0.0, 1.0], # S
    [-0.7, 116.1,  8.6,  5.60,  0.0, 0.0, 1.0], # T
    [-0.9, 227.8,  5.4,  5.89,  0.0, 1.0, 0.5], # W
    [-1.3, 193.6,  6.2,  5.66,  0.0, 1.0, 1.0], # Y
    [ 4.2, 140.0,  5.9,  5.96,  0.0, 0.0, 0.0], # V
], dtype=np.float32)

_PHY_NORM = _RAW_PHY.copy()
for c in range(4):
    _PHY_NORM[:, c] = (_RAW_PHY[:, c] - _RAW_PHY[:, c].mean()) / (_RAW_PHY[:, c].std() + 1e-6)

# Combined 29-d per-residue table (+ 20 unknown 'X' row = zeros)
# [20 BLOSUM62, 7 physchem, is_Cys, is_Pro]
_AA_TABLE = np.zeros((21, 29), dtype=np.float32)
_AA_TABLE[:20, :20] = _BLOSUM62
_AA_TABLE[:20, 20:27] = _PHY_NORM
_AA_TABLE[AA_TO_IDX["C"], 27] = 1.0
_AA_TABLE[AA_TO_IDX["P"], 28] = 1.0

AG_BIO_DIM = 30  # 29 + N-glycosylation sequon flag (N-X-S/T, X!=P)
AB_BIO_DIM = 33  # 29 + [is_CDR1, is_CDR2, is_CDR3, rel_pos]


def seq_to_indices(seq: str) -> np.ndarray:
    return np.fromiter((AA_TO_IDX.get(c, 20) for c in seq), dtype=np.int32, count=len(seq))


def compute_antigen_chain_bio(seq: str) -> np.ndarray:
    """Return [L, 30] float32 biophysical + BLOSUM62 + N-glycosylation sequon features."""
    L = len(seq)
    idx = seq_to_indices(seq)
    out = np.zeros((L, AG_BIO_DIM), dtype=np.float32)
    out[:, :29] = _AA_TABLE[idx]
    # Mark N-linked glycosylation sequon (N-X-S/T, X != P) — crucial for viral glycoproteins (EBV gB/gH-gL, CHIKV E3-E2-E1)
    for i in range(L - 2):
        if seq[i] == "N" and seq[i + 1] != "P" and seq[i + 2] in ("S", "T"):
            out[i, 29] = 1.0
            out[i + 1, 29] = 0.5
            out[i + 2, 29] = 0.5
    return out


def annotate_cdr_approx(seq: str, is_heavy: bool = True) -> np.ndarray:
    """
    Fast anchor-based IMGT-like CDR1/CDR2/CDR3 loop mask [L, 3].
    Uses conserved Cys23, Trp41, Cys104, and [WF]G.G J-motif anchors.
    """
    L = len(seq)
    cdr = np.zeros((L, 3), dtype=np.float32)
    if L < 75:
        return cdr
    # Conserved C23 (around idx 18..27)
    c1 = next((i for i in range(17, min(30, L)) if seq[i] == "C"), 22)
    # Conserved W41 (around c1+10 .. c1+22)
    w1 = next((i for i in range(c1 + 9, min(c1 + 24, L)) if seq[i] == "W"), min(c1 + 14, L - 1))
    # CDR1: between c1+4 and w1-2
    s1, e1 = min(c1 + 4, L), min(max(c1 + 5, w1 - 2), L)
    cdr[s1:e1, 0] = 1.0
    # CDR2: approx w1+13 .. w1+23 (H) or w1+14 .. w1+20 (L)
    if is_heavy:
        s2, e2 = min(w1 + 13, L), min(w1 + 23, L)
    else:
        s2, e2 = min(w1 + 14, L), min(w1 + 20, L)
    cdr[s2:e2, 1] = 1.0
    # Conserved C104 (second Cys near end, around L-38 .. L-14)
    c2_candidates = [i for i in range(max(w1 + 35, 75), max(L - 10, 76)) if i < L and seq[i] == "C"]
    c2 = c2_candidates[-1] if c2_candidates else max(e2 + 25, L - 22)
    # Conserved WG.G (H) or FG.G (L) after c2
    m = re.search(r"[WF]G.G", seq[c2 + 3:])
    j_start = (c2 + 3 + m.start()) if m else min(c2 + 14, L)
    cdr[min(c2 + 1, L):min(j_start, L), 2] = 1.0
    return cdr


def compute_antibody_bio(seq: str, is_heavy: bool = True) -> np.ndarray:
    """Return [L, 33] float32 BLOSUM62 + physchem + Cys/Pro + CDR1/2/3 + rel_pos."""
    L = len(seq)
    idx = seq_to_indices(seq)
    out = np.zeros((L, AB_BIO_DIM), dtype=np.float32)
    out[:, :29] = _AA_TABLE[idx]
    out[:, 29:32] = annotate_cdr_approx(seq, is_heavy=is_heavy)
    out[:, 32] = np.linspace(0.0, 1.0, L, dtype=np.float32)
    return out
