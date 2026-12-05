"""Fast-Kill CPU Probe (v2): Multi-View Raw-Sequence Alignment kNN + Cluster/Chem Reweighting + Dual-Task S1.

Zero GPU usage, zero model retraining, zero Test access.
1. Reuses existing PAM30_sw + BLOSUM62_sw Top-64 cache (runs/_cache/v2_val_train_sw_top64.npz).
2. Computes 2 orthogonal raw-sequence alignment views via C OpenMP / Numba (~50s CPU total):
   - BLOSUM62_nw : Exact Gotoh Global Needleman-Wunsch (full-length homology, penalizes overhangs)
   - BioPhys_sw  : Biophysical Amphipathic Matrix SW (charge/hydrophobic periodicity for <0.50 AMP/CPP)
3. Runs strict 5-Fold Cluster OOF ablations (every hyperparameter fitted strictly inside fold `tr`):
   - A. Channel & Kernel ablation (fixed a0/tau scaling, BLOSUM62_sw / PAM30_sw / BLOSUM62_nw / BioPhys_sw)
   - B. Cluster-Deduplicated / Inverse-Cluster-Size voting (stops giant Train clusters drowning minority hits)
   - C. Chemistry/Chirality match reweighting (real_mod + D-AA, targeting GZ & D-AA)
   - D. Calibrated Log-Odds vs Gated LLR fusion + Dual-Task major15 Align-kNN + S1 ExactMutex
   - E. Confidence-Adaptive 2D Gate (s_max + PLM uncertainty)
"""

import argparse
import csv
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

from mfp_nova.bio_taxonomy import granularity_mutex_matrix, partial_label_bio_eval
from mfp_nova.data import PeptideData
from mfp_nova.decisions import compute_train_pair_coupling, expected_jaccard_decode
from mfp_nova.multimodal import extract_real_mod_flags, function_projection, label_statistics
from probe_stage2b_offline import cluster_folds, fit_prior_aware_bce, logit, sample_jaccard, sigmoid
from probe_stage5_b0 import fit_pair_and_card_grid
from scipy.optimize import minimize

NCBI_AA = "ARNDCQEGHILKMFPSTWYV"
AA_TO_IDX = {aa: i for i, aa in enumerate(NCBI_AA)}

BLOSUM62 = np.array([
    [ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0],
    [-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3],
    [-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3],
    [-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3],
    [ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1],
    [-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2],
    [-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2],
    [ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3],
    [-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3],
    [-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3],
    [-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1],
    [-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2],
    [-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1],
    [-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1],
    [-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2],
    [ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2],
    [ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0],
    [-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3],
    [-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1],
    [ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4],
], dtype=np.int16)

PAM30 = np.array([
    [ 6,-7,-4,-3,-6,-4,-2,-2,-7,-5,-6,-7,-5,-8,-2, 0,-1,-13,-8,-2],
    [-7, 8,-6,-10,-8,-2,-9,-9,-2,-5,-8, 0,-4,-9,-4,-3,-6,-2,-10,-8],
    [-4,-6, 8, 2,-11,-3,-2,-3, 0,-5,-7,-1,-9,-9,-6, 0,-2,-8,-4,-8],
    [-3,-10, 2, 8,-14,-2, 2,-3,-4,-7,-12,-4,-11,-15,-8,-4,-5,-15,-11,-8],
    [-6,-8,-11,-14,10,-14,-14,-9,-7,-6,-15,-14,-13,-13,-8,-3,-8,-15,-4,-6],
    [-4,-2,-3,-2,-14, 8, 1,-7, 1,-8,-5,-3,-4,-13,-3,-5,-5,-13,-12,-7],
    [-2,-9,-2, 2,-14, 1, 8,-4,-5,-5,-9,-4,-7,-14,-5,-4,-6,-17,-8,-6],
    [-2,-9,-3,-3,-9,-7,-4, 6,-9,-11,-10,-7,-8,-9,-6,-2,-6,-15,-14,-5],
    [-7,-2, 0,-4,-7, 1,-5,-9, 9,-9,-6,-6,-10,-6,-4,-6,-7,-7,-3,-6],
    [-5,-5,-5,-7,-6,-8,-5,-11,-9, 8,-1,-6,-1,-2,-8,-7,-2,-14,-6, 2],
    [-6,-8,-7,-12,-15,-5,-9,-10,-6,-1, 7,-8, 1,-3,-7,-8,-7,-6,-7,-2],
    [-7, 0,-1,-4,-14,-3,-4,-7,-6,-6,-8, 7,-2,-14,-6,-4,-3,-12,-9,-9],
    [-5,-4,-9,-11,-13,-4,-7,-8,-10,-1, 1,-2,11,-4,-8,-5,-4,-13,-11,-1],
    [-8,-9,-9,-15,-13,-13,-14,-9,-6,-2,-3,-14,-4, 9,-10,-6,-9,-4, 2,-8],
    [-2,-4,-6,-8,-8,-3,-5,-6,-4,-8,-7,-6,-8,-10, 8,-2,-4,-14,-13,-6],
    [ 0,-3, 0,-4,-3,-5,-4,-2,-6,-7,-8,-4,-5,-6,-2, 6, 0,-5,-7,-6],
    [-1,-6,-2,-5,-8,-5,-6,-6,-7,-2,-7,-3,-4,-9,-4, 0, 7,-13,-6,-3],
    [-13,-2,-8,-15,-15,-13,-17,-15,-7,-14,-6,-12,-13,-4,-14,-5,-13,13,-5,-15],
    [-8,-10,-4,-11,-4,-12,-8,-14,-3,-6,-7,-9,-11, 2,-13,-7,-6,-5,10,-7],
    [-2,-8,-8,-8,-6,-7,-6,-5,-6, 2,-2,-9,-1,-8,-6,-6,-3,-15,-7, 7],
], dtype=np.int16)


def build_biophys_matrix():
    """Biophysical amphipathic substitution matrix (charge/hydrophobic periodicity for AMP/CPP)."""
    # Groups: 0=Pos(K,R), 1=His(H), 2=Neg(D,E), 3=Aliph(I,L,V,M), 4=Arom(F,W,Y), 5=Small(A), 6=Polar(S,T,N,Q), 7=Cys(C), 8=Gly(G), 9=Pro(P)
    grp_map = {
        "K": 0, "R": 0, "H": 1, "D": 2, "E": 2,
        "I": 3, "L": 3, "V": 3, "M": 3, "F": 4, "W": 4, "Y": 4,
        "A": 5, "S": 6, "T": 6, "N": 6, "Q": 6, "C": 7, "G": 8, "P": 9,
    }
    # 10x10 biophysical group similarity
    gmat = np.array([
        # Pos His Neg Ali Aro Ala Pol Cys Gly Pro
        [  5,  3, -6, -4, -3, -2,  0, -4, -3, -3],  # Pos (K,R)
        [  3,  6, -2, -3,  0, -2,  1, -3, -2, -3],  # His (H)
        [ -6, -2,  5, -4, -4, -2,  0, -4, -2, -2],  # Neg (D,E)
        [ -4, -3, -4,  4,  2,  2, -2,  0, -3, -3],  # Ali (I,L,V,M)
        [ -3,  0, -4,  2,  5, -1, -2, -2, -4, -4],  # Aro (F,W,Y)
        [ -2, -2, -2,  2, -1,  4,  1, -1,  0, -1],  # Ala (A)
        [  0,  1,  0, -2, -2,  1,  3, -2, -1, -2],  # Pol (S,T,N,Q)
        [ -4, -3, -4,  0, -2, -1, -2,  9, -3, -4],  # Cys (C)
        [ -3, -2, -2, -3, -4,  0, -1, -3,  6, -2],  # Gly (G)
        [ -3, -3, -2, -3, -4, -1, -2, -4, -2,  7],  # Pro (P)
    ], dtype=np.int16)
    mat = np.zeros((20, 20), dtype=np.int16)
    for i, a in enumerate(NCBI_AA):
        for j, b in enumerate(NCBI_AA):
            s = gmat[grp_map[a], grp_map[b]]
            if i == j:
                s = max(s + 1, s)  # slight exact-residue preference
            mat[i, j] = s
    return mat


BIOPHYS = build_biophys_matrix()
assert np.array_equal(BLOSUM62, BLOSUM62.T) and np.array_equal(PAM30, PAM30.T) and np.array_equal(BIOPHYS, BIOPHYS.T)

_C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int sw_gotoh(
    const int8_t *q, int lq, const int8_t *t, int lt,
    const int16_t *mat, int go, int ge
) {
    int H[128], E[128];
    for (int j = 0; j <= lt; ++j) { H[j] = 0; E[j] = -1000000; }
    int best = 0;
    for (int i = 0; i < lq; ++i) {
        const int16_t *row = mat + ((int)q[i]) * 20;
        int prev_diag = 0, F = -1000000;
        for (int j = 1; j <= lt; ++j) {
            int hj_prev = H[j];
            int sub = prev_diag + (int)row[t[j - 1]];
            int e_open = hj_prev - go, e_ext = E[j] - ge;
            int e_val = (e_open > e_ext) ? e_open : e_ext;
            E[j] = e_val;
            int f_open = H[j - 1] - go, f_ext = F - ge;
            F = (f_open > f_ext) ? f_open : f_ext;
            int h = sub;
            if (e_val > h) h = e_val;
            if (F > h) h = F;
            if (h < 0) h = 0;
            prev_diag = hj_prev;
            H[j] = h;
            if (h > best) best = h;
        }
    }
    return best;
}

static inline int nw_gotoh(
    const int8_t *q, int lq, const int8_t *t, int lt,
    const int16_t *mat, int go, int ge
) {
    int H[128], E[128];
    H[0] = 0; E[0] = -1000000;
    for (int j = 1; j <= lt; ++j) {
        H[j] = -(go + (j - 1) * ge);
        E[j] = -1000000;
    }
    for (int i = 0; i < lq; ++i) {
        const int16_t *row = mat + ((int)q[i]) * 20;
        int prev_diag = H[0];
        H[0] = -(go + i * ge);
        int F = -1000000;
        for (int j = 1; j <= lt; ++j) {
            int hj_prev = H[j];
            int sub = prev_diag + (int)row[t[j - 1]];
            int e_open = hj_prev - go, e_ext = E[j] - ge;
            int e_val = (e_open > e_ext) ? e_open : e_ext;
            E[j] = e_val;
            int f_open = H[j - 1] - go, f_ext = F - ge;
            F = (f_open > f_ext) ? f_open : f_ext;
            int h = sub;
            if (e_val > h) h = e_val;
            if (F > h) h = F;
            prev_diag = hj_prev;
            H[j] = h;
        }
    }
    return H[lt];
}

static inline void insert_topk(int32_t *idx_buf, float *sc_buf, int k, int32_t cand_i, float cand_s) {
    if (cand_s <= sc_buf[k - 1]) return;
    int pos = k - 1;
    while (pos > 0 && cand_s > sc_buf[pos - 1]) {
        sc_buf[pos] = sc_buf[pos - 1];
        idx_buf[pos] = idx_buf[pos - 1];
        --pos;
    }
    sc_buf[pos] = cand_s;
    idx_buf[pos] = cand_i;
}

void align_topk_batch(
    const int8_t *q_seqs, const int32_t *q_off, const int32_t *q_len, const float *q_self, int nq,
    const int8_t *t_seqs, const int32_t *t_off, const int32_t *t_len, const float *t_self, int nt,
    const int16_t *mat, int go, int ge, int top_k, int is_global,
    int32_t *out_sym_idx, float *out_sym_sc,
    int32_t *out_qn_idx, float *out_qn_sc
) {
    #pragma omp parallel for schedule(dynamic, 16)
    for (int qi = 0; qi < nq; ++qi) {
        const int8_t *q = q_seqs + q_off[qi];
        int lq = q_len[qi];
        float sq = q_self[qi];
        float inv_sq = (sq > 0.0f) ? (1.0f / sq) : 0.0f;
        float inv_sqrt_sq = (sq > 0.0f) ? (1.0f / sqrtf(sq)) : 0.0f;

        int32_t *si = out_sym_idx + (size_t)qi * top_k;
        float   *ss = out_sym_sc  + (size_t)qi * top_k;
        int32_t *qi_b = out_qn_idx + (size_t)qi * top_k;
        float   *qs_b = out_qn_sc  + (size_t)qi * top_k;

        for (int k = 0; k < top_k; ++k) {
            si[k] = -1; ss[k] = -1e9f;
            qi_b[k] = -1; qs_b[k] = -1e9f;
        }
        for (int ti = 0; ti < nt; ++ti) {
            int raw = is_global
                ? nw_gotoh(q, lq, t_seqs + t_off[ti], t_len[ti], mat, go, ge)
                : sw_gotoh(q, lq, t_seqs + t_off[ti], t_len[ti], mat, go, ge);
            if (!is_global && raw <= 0) continue;
            float fraw = (float)raw;
            float s_qn = fraw * inv_sq;
            float s_sym = fraw * inv_sqrt_sq / sqrtf(t_self[ti]);
            insert_topk(si, ss, top_k, ti, s_sym);
            insert_topk(qi_b, qs_b, top_k, ti, s_qn);
        }
    }
}
"""


def pack_sequences(seq_array, mat):
    seqs, offs, lens, self_sc = [], [], [], []
    cur = 0
    diag = np.diag(mat).astype(np.float32)
    for s in seq_array:
        arr = [AA_TO_IDX.get(ch, 0) for ch in str(s).strip().upper()]
        if not arr:
            arr = [0]
        seqs.extend(arr)
        offs.append(cur)
        lens.append(len(arr))
        self_sc.append(float(diag[arr].sum()))
        cur += len(arr)
    return (
        np.asarray(seqs, dtype=np.int8),
        np.asarray(offs, dtype=np.int32),
        np.asarray(lens, dtype=np.int32),
        np.asarray(self_sc, dtype=np.float32),
    )


def _compile_c_backend():
    if sys.platform == "win32":
        return None
    cc = next((shutil.which(n) for n in ("gcc", "cc", "clang", "x86_64-conda-linux-gnu-gcc") if shutil.which(n)), None)
    if not cc:
        return None
    h = hashlib.md5(_C_SOURCE.encode("utf-8")).hexdigest()[:10]
    so_path = Path(tempfile.gettempdir()) / f"mfp_align_gotoh_{h}.so"
    if not so_path.exists():
        c_path = so_path.with_suffix(".c")
        c_path.write_text(_C_SOURCE, encoding="utf-8")
        cmd = [cc, "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  [Warn] C compile failed ({cc}): {res.stderr.strip()}", flush=True)
            return None
    lib = ctypes.CDLL(str(so_path))
    lib.align_topk_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def run_align_topk(q_seqs_str, t_seqs_str, mat, gap_open, gap_extend, top_k=64, is_global=False, threads=0):
    go, ge = int(gap_open + gap_extend), int(gap_extend)
    q_s, q_o, q_l, q_self = pack_sequences(q_seqs_str, mat)
    t_s, t_o, t_l, t_self = pack_sequences(t_seqs_str, mat)
    nq, nt = len(q_l), len(t_l)
    sym_idx = np.full((nq, top_k), -1, dtype=np.int32)
    sym_sc = np.full((nq, top_k), -1e9, dtype=np.float32)
    qn_idx = np.full((nq, top_k), -1, dtype=np.int32)
    qn_sc = np.full((nq, top_k), -1e9, dtype=np.float32)
    if threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(threads)

    lib = _compile_c_backend()
    if lib is not None:
        mode = "NW-Global" if is_global else "SW-Local"
        print(f"  [Backend] C OpenMP {mode} (nq={nq}, nt={nt}, top_k={top_k})", flush=True)
        t0 = time.time()
        mat_c = np.ascontiguousarray(mat, dtype=np.int16)
        lib.align_topk_batch(
            q_s.ctypes.data, q_o.ctypes.data, q_l.ctypes.data, q_self.ctypes.data, nq,
            t_s.ctypes.data, t_o.ctypes.data, t_l.ctypes.data, t_self.ctypes.data, nt,
            mat_c.ctypes.data, go, ge, top_k, 1 if is_global else 0,
            sym_idx.ctypes.data, sym_sc.ctypes.data, qn_idx.ctypes.data, qn_sc.ctypes.data,
        )
        print(f"  [Done] C OpenMP finished in {time.time() - t0:.1f}s", flush=True)
        return sym_idx, sym_sc, qn_idx, qn_sc

    from numba import njit, prange, set_num_threads
    if threads > 0:
        set_num_threads(threads)
    mode = "NW-Global" if is_global else "SW-Local"
    print(f"  [Backend] Numba {mode} (nq={nq}, nt={nt}, top_k={top_k})", flush=True)

    @njit(parallel=True, fastmath=False)
    def _numba_align(q_s, q_o, q_l, q_self, t_s, t_o, t_l, t_self, mat_2d, go_c, ge_c, k_val, glob,
                     o_si, o_ss, o_qi, o_qs):
        n_q, n_t = len(q_l), len(t_l)
        for qi in prange(n_q):
            qo, lq, sq = q_o[qi], q_l[qi], q_self[qi]
            inv_sq = 1.0 / sq if sq > 0.0 else 0.0
            inv_sqrt_sq = 1.0 / np.sqrt(sq) if sq > 0.0 else 0.0
            H = np.zeros(128, dtype=np.int32)
            E = np.zeros(128, dtype=np.int32)
            for ti in range(n_t):
                to, lt = t_o[ti], t_l[ti]
                if glob == 1:
                    H[0] = 0
                    E[0] = -1000000
                    for j in range(1, lt + 1):
                        H[j] = -(go_c + (j - 1) * ge_c)
                        E[j] = -1000000
                    for i in range(lq):
                        q_aa = q_s[qo + i]
                        prev_diag = H[0]
                        H[0] = -(go_c + i * ge_c)
                        F = -1000000
                        for j in range(1, lt + 1):
                            hj_prev = H[j]
                            sub = prev_diag + int(mat_2d[q_aa, t_s[to + j - 1]])
                            e_open, e_ext = hj_prev - go_c, E[j] - ge_c
                            e_val = e_open if e_open > e_ext else e_ext
                            E[j] = e_val
                            f_open, f_ext = H[j - 1] - go_c, F - ge_c
                            F = f_open if f_open > f_ext else f_ext
                            h = sub
                            if e_val > h:
                                h = e_val
                            if F > h:
                                h = F
                            prev_diag = hj_prev
                            H[j] = h
                    raw = H[lt]
                else:
                    for j in range(lt + 1):
                        H[j] = 0
                        E[j] = -1000000
                    best = 0
                    for i in range(lq):
                        q_aa = q_s[qo + i]
                        prev_diag = 0
                        F = -1000000
                        for j in range(1, lt + 1):
                            hj_prev = H[j]
                            sub = prev_diag + int(mat_2d[q_aa, t_s[to + j - 1]])
                            e_open, e_ext = hj_prev - go_c, E[j] - ge_c
                            e_val = e_open if e_open > e_ext else e_ext
                            E[j] = e_val
                            f_open, f_ext = H[j - 1] - go_c, F - ge_c
                            F = f_open if f_open > f_ext else f_ext
                            h = sub
                            if e_val > h:
                                h = e_val
                            if F > h:
                                h = F
                            if h < 0:
                                h = 0
                            prev_diag = hj_prev
                            H[j] = h
                            if h > best:
                                best = h
                    raw = best
                    if raw <= 0:
                        continue
                fraw = np.float32(raw)
                s_qn = fraw * np.float32(inv_sq)
                s_sym = fraw * np.float32(inv_sqrt_sq) / np.sqrt(t_self[ti])
                if s_sym > o_ss[qi, k_val - 1]:
                    pos = k_val - 1
                    while pos > 0 and s_sym > o_ss[qi, pos - 1]:
                        o_ss[qi, pos] = o_ss[qi, pos - 1]
                        o_si[qi, pos] = o_si[qi, pos - 1]
                        pos -= 1
                    o_ss[qi, pos] = s_sym
                    o_si[qi, pos] = ti
                if s_qn > o_qs[qi, k_val - 1]:
                    pos = k_val - 1
                    while pos > 0 and s_qn > o_qs[qi, pos - 1]:
                        o_qs[qi, pos] = o_qs[qi, pos - 1]
                        o_qi[qi, pos] = o_qi[qi, pos - 1]
                        pos -= 1
                    o_qs[qi, pos] = s_qn
                    o_qi[qi, pos] = ti

    t0 = time.time()
    _numba_align(q_s, q_o, q_l, q_self, t_s, t_o, t_l, t_self, mat, go, ge, top_k, 1 if is_global else 0,
                 sym_idx, sym_sc, qn_idx, qn_sc)
    print(f"  [Done] Numba finished in {time.time() - t0:.1f}s", flush=True)
    return sym_idx, sym_sc, qn_idx, qn_sc


def read_chem5_flags(data_root, row_ids, d_any):
    """Load exact 5-bit experimental chemistry/chirality flags [real_n_ac, real_c_am, has_cyclic, has_other_ptm, has_d]."""
    rec_path = Path(data_root) / "records.csv"
    flags_by_row = {}
    with rec_path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            tokens = []
            for k in ("N-terminal modification", "C-terminal modification", "Post translation modifications"):
                v = r[k].strip()
                if v.lower() not in ("", "nan", "nd", "none"):
                    tokens.append(f"{k}:{v}")
            parts = r["HELM notation"].split("$")
            if len(parts) > 1 and parts[1].strip():
                tokens.append("connection:" + parts[1].strip())
            flags_by_row[int(r["row_id"])] = extract_real_mod_flags(tokens)
    m4 = np.array([flags_by_row[int(rid)] for rid in row_ids], dtype=bool)
    return np.concatenate([m4, np.asarray(d_any, dtype=bool)[:, None]], axis=1)  # (N, 5)


def knn_probabilities(
    nbr_idx, nbr_sc, y_train, prior, top_k=16, tau=12.0, alpha0=0.05,
    cl_tr=None, cluster_mode="none",
    chem_q=None, chem_t=None, beta_chem=0.0,
    return_neff=False,
):
    """Kernel-weighted posterior P_knn(y_c=1 | q) with optional cluster dedup & 5-bit chemistry Hamming penalty."""
    idx = nbr_idx[:, :top_k]
    sc = np.clip(nbr_sc[:, :top_k].astype(np.float64), -2.0, 1.0)
    valid = (idx >= 0) & (sc > -1e5)
    safe_idx = np.where(valid, idx, 0)
    w = np.where(valid, np.exp(float(tau) * (sc - 1.0)), 0.0)

    if cluster_mode == "dedup" and cl_tr is not None:
        nbr_cl = cl_tr[safe_idx]
        dup = np.zeros_like(valid)
        for j in range(1, top_k):
            dup[:, j] = (nbr_cl[:, :j] == nbr_cl[:, j:j + 1]).any(axis=1)
        w = np.where(dup, 0.0, w)
    elif cluster_mode == "inv_count" and cl_tr is not None:
        nbr_cl = cl_tr[safe_idx]
        same_cnt = (nbr_cl[:, :, None] == nbr_cl[:, None, :]).sum(axis=2).astype(np.float64)
        w = w / np.maximum(same_cnt, 1.0)

    if float(beta_chem) != 0.0 and chem_q is not None and chem_t is not None:
        # 5-bit Hamming distance between query chemistry/chirality and each Train neighbor
        ham = (chem_q[:, None, :] != chem_t[safe_idx]).sum(axis=2).astype(np.float64)
        w = w * np.exp(-float(beta_chem) * ham)

    w_sum = w.sum(axis=1, keepdims=True)
    y_nbr = y_train[safe_idx].astype(np.float64)
    num = np.einsum("nk,nkc->nc", w, y_nbr) + float(alpha0) * prior[None, :]
    den = w_sum + float(alpha0)
    p = np.clip(num / np.maximum(den, 1e-12), 1e-6, 1.0 - 1e-6)
    if return_neff:
        return p, w_sum[:, 0]
    return p


def fit_multiview_bce_weights(z_plm_tr, z_views_tr, y_tr, gate_tr, l2=1e-3):
    """Fit nonnegative global weights for PLM + K calibrated alignment views via BCE L-BFGS (zero per-class DOF)."""
    k = len(z_views_tr)
    y = y_tr.astype(np.float64)
    g = gate_tr[:, None]

    def loss_and_grad(params):
        w_plm = params[0]
        w_v = params[1:1 + k]
        bias = params[1 + k]
        z = w_plm * z_plm_tr + bias
        for j in range(k):
            z = z + w_v[j] * g * z_views_tr[j]
        # Stable BCE: mean(softplus(z) - y*z)
        bce = np.mean(np.logaddexp(0.0, z) - y * z)
        reg = 0.5 * l2 * float(np.sum((w_plm - 1.0) ** 2) + np.sum(w_v ** 2) + bias ** 2)
        diff = (sigmoid(z) - y) / float(y.size)
        grad = np.zeros_like(params)
        grad[0] = float(np.sum(diff * z_plm_tr)) + l2 * (w_plm - 1.0)
        for j in range(k):
            grad[1 + j] = float(np.sum(diff * g * z_views_tr[j])) + l2 * w_v[j]
        grad[1 + k] = float(np.sum(diff)) + l2 * bias
        return float(bce + reg), grad

    x0 = np.array([1.0] + [0.05] * k + [0.0], dtype=np.float64)
    bounds = [(0.5, 1.5)] + [(0.0, 0.8)] * k + [(-1.0, 1.0)]
    res = minimize(loss_and_grad, x0, jac=True, method="L-BFGS-B", bounds=bounds)
    return res.x


def eval_ranking(y_true, probs, tail_mask):
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    aps = np.array([average_precision_score(y[:, c], p[:, c]) if y[:, c].any() else np.nan for c in range(y.shape[1])])
    return (
        float(np.nanmean(aps)) * 100.0,
        float(np.nanmean(aps[tail_mask])) * 100.0,
        float(average_precision_score(y.ravel(), p.ravel())) * 100.0,
        float(y[np.arange(len(y)), p.argmax(axis=1)].mean()) * 100.0,
    )


def mutex_implied_axis_logits(cal_logits_39, proj_39x15, labels39):
    z = np.asarray(cal_logits_39, dtype=np.float64)
    n, a = z.shape[0], proj_39x15.shape[1]
    out = np.zeros((n, a), dtype=np.float64)
    for ax in range(a):
        cols = np.flatnonzero(proj_39x15[:, ax])
        if len(cols) == 1:
            out[:, ax] = z[:, cols[0]]
            continue
        unk = [c for c in cols if labels39[c].endswith("__unknown")]
        sub = [c for c in cols if not labels39[c].endswith("__unknown")]
        log_prod = np.sum(np.logaddexp(0.0, z[:, sub]), axis=1)
        log_sub_any = log_prod + np.log(np.maximum(1.0 - np.exp(-np.maximum(log_prod, 1e-12)), 1e-12))
        out[:, ax] = np.logaddexp(z[:, unk[0]], log_sub_any) if unk else log_sub_any
    return out


def s1_axis_pot_decode(cal_logits_39, delta_15, proj_39x15, top_m=8, mutex_matrix=None,
                       pair_matrix=None, pair_weight=0.0, card_bias=0.0, gamma_s1=0.0):
    probs = sigmoid(cal_logits_39)
    n, c = probs.shape
    m = min(int(top_m), c)
    order = np.argsort(-probs, axis=1)
    top_idx = order[:, :m]
    z_top = np.take_along_axis(cal_logits_39, top_idx, axis=1).astype(np.float32)

    states = np.array([[(s >> j) & 1 for j in range(m)] for s in range(1 << m)], dtype=np.float32)
    cand_s = states[1:]
    state_sizes = states.sum(axis=1)
    inter = states @ cand_s.T
    union_base = state_sizes[:, None] + cand_s.sum(axis=1, keepdims=True).T - inter
    j_mat = np.where(union_base > 0, inter / np.maximum(union_base, 1.0), 0.0).astype(np.float32)

    mutex = np.asarray(mutex_matrix, dtype=bool) if mutex_matrix is not None else None
    pair_mat = np.asarray(pair_matrix, dtype=np.float32) if pair_matrix is not None else None
    use_pair = pair_mat is not None and float(pair_weight) != 0.0
    pair_in_s = np.triu(states[:, :, None] * states[:, None, :], k=1) if (mutex is not None or use_pair) else None
    pair_in_c = pair_in_s[1:] if pair_in_s is not None else None
    label_axis = np.argmax(proj_39x15, axis=1)
    use_s1 = delta_15 is not None and float(gamma_s1) != 0.0

    pred = np.zeros((n, c), dtype=bool)
    for start in range(0, n, 1024):
        end = min(start + 1024, n)
        idx_b = top_idx[start:end]
        energy = z_top[start:end] @ states.T
        if float(card_bias) != 0.0:
            energy += float(card_bias) * state_sizes[None, :]
        if use_pair:
            sub_p = pair_mat[idx_b[:, :, None], idx_b[:, None, :]]
            energy += float(pair_weight) * np.einsum("bmn,smn->bs", sub_p, pair_in_s)
        if use_s1:
            ax_b = label_axis[idx_b]
            ax_oh = np.eye(proj_39x15.shape[1], dtype=np.float32)[ax_b]
            active_ax = (np.einsum("sm,bma->bsa", states, ax_oh) > 0.5).astype(np.float32)
            energy += float(gamma_s1) * np.einsum("bsa,ba->bs", active_ax, delta_15[start:end].astype(np.float32))
        illegal_cand = None
        if mutex is not None:
            sub_m = mutex[idx_b[:, :, None], idx_b[:, None, :]]
            illegal_cand = np.einsum("bmn,smn->bs", sub_m, pair_in_c) > 0
            illegal_states = np.concatenate([np.zeros((end - start, 1), dtype=bool), illegal_cand], axis=1)
            energy[illegal_states] = -1e9
        energy -= energy.max(axis=1, keepdims=True)
        py = np.exp(energy)
        if mutex is not None:
            py[illegal_states] = 0.0
        py /= np.maximum(py.sum(axis=1, keepdims=True), 1e-12)
        exp_j = py @ j_mat
        if illegal_cand is not None:
            exp_j[illegal_cand] = -1.0
        best_s = cand_s[exp_j.argmax(axis=1)] > 0.5
        pred[np.arange(start, end)[:, None], idx_b] = best_s
    return pred


def print_row(name, y_val, pred, clusters_val, labels, s_max=None, d_va=None):
    no1272 = clusters_val != 1272
    j_all = sample_jaccard(y_val, pred)
    j_no = sample_jaccard(y_val[no1272], pred[no1272])
    bio = partial_label_bio_eval(y_val, pred, labels)
    extra = ""
    if s_max is not None:
        b1, b2, b3 = s_max < 0.50, (s_max >= 0.50) & (s_max < 0.70), s_max >= 0.70
        extra = (f" | <0.5={sample_jaccard(y_val[b1], pred[b1]):5.2f}%"
                 f" 0.5-0.7={sample_jaccard(y_val[b2], pred[b2]):5.2f}%"
                 f" >=0.7={sample_jaccard(y_val[b3], pred[b3]):5.2f}%")
    if d_va is not None and d_va.any():
        extra += f" | DAA={sample_jaccard(y_val[d_va], pred[d_va]):5.2f}%"
    print(
        f"  {name:34s} | Full={j_all:7.4f}% | No1272={j_no:7.4f}% | "
        f"BioAx={bio['bio_axis_jaccard_pct']:6.2f}% | Part={bio['partial_label_jaccard_pct']:6.2f}% | "
        f"GZ={bio['granularity_only_zero_rows']:3d} | CZ={bio['cross_axis_zero_rows']:4d}{extra}",
        flush=True,
    )


def load_seed_probs(run_dir, task, seeds=(42, 43, 44), stem="best_validation.npz"):
    out, row_id = [], None
    for s in seeds:
        p = next((run_dir / f"{task}_s{s}").rglob(stem))
        with np.load(p, allow_pickle=False) as z:
            out.append(np.asarray(z["probabilities"], dtype=np.float64))
            rid = np.asarray(z["row_id"])
            if row_id is None:
                row_id = rid
            elif not np.array_equal(row_id, rid):
                raise ValueError(f"row_id mismatch for {p}")
    return out, row_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/therapeutic_2025_v2")
    parser.add_argument("--cache", default="runs/_cache/v2_val_train_sw_top64.npz")
    parser.add_argument("--extra-cache", default="runs/_cache/v2_val_train_align_extra_top64.npz")
    parser.add_argument("--run-dir", default="runs/v2_final_3seed_cos65_20261204_110739")
    parser.add_argument("--extra-val-npz", nargs="*", default=[])
    parser.add_argument("--extra-m15-npz", nargs="*", default=[])
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    f39 = PeptideData(args.data_root, "fine39")
    tr39, va39 = f39.indices("train"), f39.indices("val")
    labels39 = list(f39.labels)
    y_tr = f39.y[tr39].astype(bool)
    y_va = f39.y[va39].astype(bool)
    cl_tr = np.asarray(f39.clusters[tr39], dtype=np.int64)
    cl_va = np.asarray(f39.clusters[va39], dtype=np.int64)
    rid_tr, rid_va = f39.rows[tr39], f39.rows[va39]
    d_tr = np.asarray(f39.d_mask[tr39]).any(axis=1)
    d_va = np.asarray(f39.d_mask[va39]).any(axis=1)
    chem5_tr = read_chem5_flags(args.data_root, rid_tr, d_tr)
    chem5_va = read_chem5_flags(args.data_root, rid_va, d_va)

    pos_cnt = y_tr.sum(axis=0)
    tail_mask = pos_cnt < 200
    prior = (pos_cnt.astype(np.float64) + 0.5) / (len(y_tr) + 1.0)
    st39 = label_statistics(f39.y[tr39], f39.clusters[tr39], labels39)
    logw39 = np.log(np.maximum(np.asarray(st39["positive_weights"], dtype=np.float64), 1e-6))
    mutex39 = granularity_mutex_matrix(labels39)
    pair39 = compute_train_pair_coupling(f39.y[tr39], mutex_matrix=mutex39, smoothing=25.0, clip=4.0)
    proj39 = np.asarray(function_projection(labels39, "fine39"), dtype=bool)

    # Load or compute base SW cache (PAM30 + BLOSUM62)
    cache_path = Path(args.cache)
    if cache_path.exists():
        print(f"[Cache 1/2] Loading {cache_path}", flush=True)
        z = np.load(cache_path, allow_pickle=False)
        if not np.array_equal(z["rid_va"], rid_va) or not np.array_equal(z["rid_tr"], rid_tr):
            raise ValueError("Base alignment cache row_id mismatch")
        pam_si, pam_ss = z["pam_sym_idx"], z["pam_sym_sc"]
        blo_si, blo_ss = z["blo_sym_idx"], z["blo_sym_sc"]
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        q_seqs, t_seqs = f39.sequences[va39], f39.sequences[tr39]
        pam_si, pam_ss, pam_qi, pam_qs = run_align_topk(q_seqs, t_seqs, PAM30, 9, 1, args.top_k, False, args.threads)
        blo_si, blo_ss, blo_qi, blo_qs = run_align_topk(q_seqs, t_seqs, BLOSUM62, 11, 1, args.top_k, False, args.threads)
        np.savez_compressed(
            cache_path, rid_va=rid_va, rid_tr=rid_tr,
            pam_sym_idx=pam_si, pam_sym_sc=pam_ss, pam_qn_idx=pam_qi, pam_qn_sc=pam_qs,
            blo_sym_idx=blo_si, blo_sym_sc=blo_ss, blo_qn_idx=blo_qi, blo_qn_sc=blo_qs,
        )

    # Load or compute extra alignment views (BLOSUM62 Global NW + BioPhys Amphipathic SW)
    extra_path = Path(args.extra_cache)
    if extra_path.exists():
        print(f"[Cache 2/2] Loading {extra_path}", flush=True)
        ze = np.load(extra_path, allow_pickle=False)
        if not np.array_equal(ze["rid_va"], rid_va) or not np.array_equal(ze["rid_tr"], rid_tr):
            raise ValueError("Extra alignment cache row_id mismatch")
        nw_si, nw_ss = ze["nw_sym_idx"], ze["nw_sym_sc"]
        bio_si, bio_ss = ze["bio_sym_idx"], ze["bio_sym_sc"]
    else:
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        q_seqs, t_seqs = f39.sequences[va39], f39.sequences[tr39]
        print("[Extra 1/2] Exact Global Needleman-Wunsch BLOSUM62 (go=11, ge=1)...", flush=True)
        nw_si, nw_ss, nw_qi, nw_qs = run_align_topk(q_seqs, t_seqs, BLOSUM62, 11, 1, args.top_k, True, args.threads)
        print("[Extra 2/2] Exact Biophysical Amphipathic SW (go=8, ge=1)...", flush=True)
        bio_si, bio_ss, bio_qi, bio_qs = run_align_topk(q_seqs, t_seqs, BIOPHYS, 8, 1, args.top_k, False, args.threads)
        np.savez_compressed(
            extra_path, rid_va=rid_va, rid_tr=rid_tr,
            nw_sym_idx=nw_si, nw_sym_sc=nw_ss, nw_qn_idx=nw_qi, nw_qn_sc=nw_qs,
            bio_sym_idx=bio_si, bio_sym_sc=bio_ss, bio_qn_idx=bio_qi, bio_qn_sc=bio_qs,
        )
        print(f"[Saved] {extra_path} ({extra_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    s_max_pam = pam_ss[:, 0]
    s_max_blo = blo_ss[:, 0]
    s_max_nw = nw_ss[:, 0]
    s_max_bio = bio_ss[:, 0]

    print("\n=== [Part A] 5-Bit Chem-Matched No-Dedup Standalone Diagnostics (0 PLM, 0 GPU) ===", flush=True)
    views = {
        "BLOSUM62_sw": (blo_si, blo_ss),
        "PAM30_sw": (pam_si, pam_ss),
        "BLOSUM62_nw": (nw_si, nw_ss),
        "BioPhys_sw": (bio_si, bio_ss),
    }
    w_4v = {"BLOSUM62_sw": 0.40, "PAM30_sw": 0.25, "BioPhys_sw": 0.20, "BLOSUM62_nw": 0.15}

    for beta in (0.0, 0.8, 1.5, 2.2):
        p = knn_probabilities(blo_si, blo_ss, y_tr, prior, top_k=16, tau=12.0, alpha0=0.05,
                              chem_q=chem5_va, chem_t=chem5_tr, beta_chem=beta)
        mac, tail, mic, t1 = eval_ranking(y_va, p, tail_mask)
        print(f"  BLOS62_sw Chem5(b={beta:3.1f})          | MacroAP={mac:6.2f}% | Tail18={tail:6.2f}% | MicroAP={mic:6.2f}% | Top1={t1:6.2f}%", flush=True)

    p_views_c15 = {}
    p_views_c20 = {}
    for vname, (ni, ns) in views.items():
        p_views_c15[vname] = knn_probabilities(ni, ns, y_tr, prior, top_k=16, tau=12.0, alpha0=0.05,
                                               chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)
        p_views_c20[vname] = knn_probabilities(ni, ns, y_tr, prior, top_k=16, tau=12.0, alpha0=0.05,
                                               chem_q=chem5_va, chem_t=chem5_tr, beta_chem=2.0)

    p_w4v_c15 = sum(w_4v[k] * p_views_c15[k] for k in views)
    p_w4v_c20 = sum(w_4v[k] * p_views_c20[k] for k in views)
    for lbl, pp in [("Weighted 4-View Chem5(1.5)", p_w4v_c15), ("Weighted 4-View Chem5(2.0)", p_w4v_c20)]:
        mac, tail, mic, t1 = eval_ranking(y_va, pp, tail_mask)
        print(f"  {lbl:28s} | MacroAP={mac:6.2f}% | Tail18={tail:6.2f}% | MicroAP={mic:6.2f}% | Top1={t1:6.2f}%", flush=True)

    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"\n[Info] --run-dir {run_dir} not found locally; run on V100 for Part B.", flush=True)
        return

    print(f"\n=== [Part B] Strict 5-Fold OOF Chem5 + NoDedup + Stacker Suite on {run_dir.name} ===", flush=True)
    probs39, rid39 = load_seed_probs(run_dir, "fine39")
    if not np.array_equal(rid39, rid_va):
        raise ValueError("fine39 Val row_id mismatch")
    for xp in args.extra_val_npz:
        with np.load(xp, allow_pickle=False) as z:
            if not np.array_equal(z["row_id"], rid_va):
                raise ValueError(f"row_id mismatch in {xp}")
            probs39.append(np.asarray(z["probabilities"], dtype=np.float64))

    has_m15 = (run_dir / "major15_s42").exists()
    lg15_list, y15_tr_for39, prior15, y15_va, logw15 = None, None, None, None, None
    if has_m15:
        m15 = PeptideData(args.data_root, "major15")
        tr15, va15 = m15.indices("train"), m15.indices("val")
        st15 = label_statistics(m15.y[tr15], m15.clusters[tr15], list(m15.labels))
        logw15 = np.log(np.maximum(np.asarray(st15["positive_weights"], dtype=np.float64), 1e-6))
        probs15, rid15 = load_seed_probs(run_dir, "major15")
        for xp in args.extra_m15_npz:
            with np.load(xp, allow_pickle=False) as z:
                if not np.array_equal(z["row_id"], rid15):
                    raise ValueError(f"m15 row_id mismatch in {xp}")
                probs15.append(np.asarray(z["probabilities"], dtype=np.float64))
        m15_va_pos = {int(r): i for i, r in enumerate(rid15)}
        align15 = np.array([m15_va_pos[int(r)] for r in rid39], dtype=np.int64)
        y15_va = m15.y[va15][align15].astype(np.float32)
        lg15_list = [logit(p[align15]) for p in probs15]
        m15_all_pos = {int(r): i for i, r in enumerate(m15.rows)}
        tr39_in_m15 = np.array([m15_all_pos[int(r)] for r in rid_tr], dtype=np.int64)
        y15_tr_for39 = m15.y[tr39_in_m15].astype(bool)
        prior15 = (y15_tr_for39.sum(axis=0).astype(np.float64) + 0.5) / (len(y15_tr_for39) + 1.0)

    print(f"  Loaded {len(probs39)} fine39 + {len(lg15_list) if lg15_list else 0} major15 Val models.", flush=True)

    p15_knn_c15 = None
    if has_m15:
        p15_knn_c15 = sum(
            w_4v[k] * knn_probabilities(ni, ns, y15_tr_for39, prior15, top_k=16, tau=12.0, alpha0=0.05,
                                        chem_q=chem5_va, chem_t=chem5_tr, beta_chem=1.5)
            for k, (ni, ns) in views.items()
        )
        m15_ap = float(average_precision_score(y15_va.astype(bool).ravel(), p15_knn_c15.ravel())) * 100.0
        print(f"  Standalone major15 Weighted 4-View Chem5(1.5) kNN MicroAP = {m15_ap:.2f}%", flush=True)

    folds = cluster_folds(cl_va, k=5, seed=42)
    lg39_list = [logit(p) for p in probs39]
    s_gate = 0.40 * s_max_blo + 0.25 * s_max_pam + 0.20 * s_max_bio + 0.15 * np.clip(s_max_nw, 0.0, 1.0)

    fold_plm = []
    oof_plm_base = np.zeros_like(y_va, dtype=bool)
    oof_s1_base = np.zeros_like(y_va, dtype=bool)
    for f in range(5):
        tr, va = folds != f, folds == f
        c39_tr = np.zeros((tr.sum(), 39), dtype=np.float64)
        c39_va = np.zeros((va.sum(), 39), dtype=np.float64)
        for lg in lg39_list:
            a, b0, b1 = fit_prior_aware_bce(lg[tr], y_va[tr].astype(np.float32), logw39)
            c39_tr += (a * lg[tr] + b0 - b1 * logw39[None, :]) / len(lg39_list)
            c39_va += (a * lg[va] + b0 - b1 * logw39[None, :]) / len(lg39_list)
        pw0, cb0 = fit_pair_and_card_grid(sigmoid(c39_tr), y_va[tr], mutex39, pair39, top_m=8)
        oof_plm_base[va] = expected_jaccard_decode(sigmoid(c39_va), 8, mutex39, pair39, pw0, cb0)

        c15_tr = c15_va = None
        if has_m15:
            c15_tr = np.zeros((tr.sum(), 15), dtype=np.float64)
            c15_va = np.zeros((va.sum(), 15), dtype=np.float64)
            for lg in lg15_list:
                a, b0, b1 = fit_prior_aware_bce(lg[tr], y15_va[tr], logw15)
                c15_tr += (a * lg[tr] + b0 - b1 * logw15[None, :]) / len(lg15_list)
                c15_va += (a * lg[va] + b0 - b1 * logw15[None, :]) / len(lg15_list)
            d15_tr = c15_tr - mutex_implied_axis_logits(c39_tr, proj39, labels39)
            d15_va = c15_va - mutex_implied_axis_logits(c39_va, proj39, labels39)
            best_g1, best_j1 = 0.0, -1.0
            for gs1 in (0.0, 0.5, 0.75, 1.0, 1.25):
                j = sample_jaccard(y_va[tr], s1_axis_pot_decode(c39_tr, d15_tr, proj39, 8, mutex39, pair39, pw0, cb0, gs1))
                if j > best_j1:
                    best_j1, best_g1 = j, gs1
            oof_s1_base[va] = s1_axis_pot_decode(c39_va, d15_va, proj39, 8, mutex39, pair39, pw0, cb0, best_g1)
        fold_plm.append((tr, va, c39_tr, c39_va, pw0, cb0, c15_tr, c15_va))

    print("\n--- Baselines (Strict 5-Fold OOF) ---", flush=True)
    print_row("0. PLM Base StructEJ", y_va, oof_plm_base, cl_va, labels39, s_max_pam, d_va)
    if has_m15:
        print_row("0b. S1 ExactMutex Base", y_va, oof_s1_base, cl_va, labels39, s_max_pam, d_va)

    def eval_conf2d(name, p_knn_39, use_m15_knn=True, refit_pw_cb=True, daa_safe=False):
        oof_pred = np.zeros_like(y_va, dtype=bool)
        oof_s1 = np.zeros_like(y_va, dtype=bool)
        oof_z = np.zeros((len(y_va), 39), dtype=np.float64)
        lg_k = logit(p_knn_39)
        llr_k = lg_k - logit(prior)[None, :]
        lg_k15 = logit(p15_knn_c15) if (use_m15_knn and p15_knn_c15 is not None) else None

        for tr, va, c39_tr, c39_va, pw0, cb0, c15_tr, c15_va in fold_plm:
            ak, b0k, b1k = fit_prior_aware_bce(lg_k[tr], y_va[tr].astype(np.float32), logw39)
            zk_tr = ak * lg_k[tr] + b0k - b1k * logw39[None, :]
            zk_va = ak * lg_k[va] + b0k - b1k * logw39[None, :]

            unc_tr = (1.0 - sigmoid(c39_tr).max(axis=1))[:, None]
            unc_va = (1.0 - sigmoid(c39_va).max(axis=1))[:, None]
            best_cfg, best_j = (0.22, 0.35, 0.45), -1.0
            for s0 in (0.35, 0.45, 0.55):
                gt = sigmoid(10.0 * (s_gate[tr] - s0))[:, None]
                for lam in (0.15, 0.22, 0.30, 0.38):
                    for u_w in (0.0, 0.35, 0.70):
                        w_tr = np.clip(lam * gt * (1.0 + u_w * unc_tr), 0.0, 0.65)
                        if daa_safe:
                            # Keep StereoCapGate PLM logit unshrunk on D-AA rows; add mild LLR only
                            z_try = np.where(d_va[tr][:, None], c39_tr + 0.5 * w_tr * llr_k[tr], (1.0 - w_tr) * c39_tr + w_tr * zk_tr)
                        else:
                            z_try = (1.0 - w_tr) * c39_tr + w_tr * zk_tr
                        j = sample_jaccard(y_va[tr], expected_jaccard_decode(sigmoid(z_try), 8, mutex39, pair39, pw0, cb0))
                        if j > best_j:
                            best_j, best_cfg = j, (lam, u_w, s0)
            lam, u_w, s0 = best_cfg
            w_tr = np.clip(lam * sigmoid(10.0 * (s_gate[tr] - s0))[:, None] * (1.0 + u_w * unc_tr), 0.0, 0.65)
            w_va = np.clip(lam * sigmoid(10.0 * (s_gate[va] - s0))[:, None] * (1.0 + u_w * unc_va), 0.0, 0.65)
            if daa_safe:
                z_tr = np.where(d_va[tr][:, None], c39_tr + 0.5 * w_tr * llr_k[tr], (1.0 - w_tr) * c39_tr + w_tr * zk_tr)
                z_va = np.where(d_va[va][:, None], c39_va + 0.5 * w_va * llr_k[va], (1.0 - w_va) * c39_va + w_va * zk_va)
            else:
                z_tr = (1.0 - w_tr) * c39_tr + w_tr * zk_tr
                z_va = (1.0 - w_va) * c39_va + w_va * zk_va

            pw, cb = fit_pair_and_card_grid(sigmoid(z_tr), y_va[tr], mutex39, pair39, top_m=8) if refit_pw_cb else (pw0, cb0)
            oof_z[va] = z_va
            oof_pred[va] = expected_jaccard_decode(sigmoid(z_va), 8, mutex39, pair39, pw, cb)

            if has_m15:
                m15_tr, m15_va = c15_tr, c15_va
                if lg_k15 is not None:
                    a15, b015, b115 = fit_prior_aware_bce(lg_k15[tr], y15_va[tr], logw15)
                    zk15_tr = a15 * lg_k15[tr] + b015 - b115 * logw15[None, :]
                    zk15_va = a15 * lg_k15[va] + b015 - b115 * logw15[None, :]
                    gt15_tr = 0.25 * sigmoid(10.0 * (s_gate[tr] - 0.45))[:, None]
                    gt15_va = 0.25 * sigmoid(10.0 * (s_gate[va] - 0.45))[:, None]
                    m15_tr = (1.0 - gt15_tr) * c15_tr + gt15_tr * zk15_tr
                    m15_va = (1.0 - gt15_va) * c15_va + gt15_va * zk15_va
                d15_tr = m15_tr - mutex_implied_axis_logits(z_tr, proj39, labels39)
                d15_va = m15_va - mutex_implied_axis_logits(z_va, proj39, labels39)
                best_gs1, best_js1 = 0.0, -1.0
                for gs1 in (0.0, 0.5, 0.75, 1.0, 1.25):
                    j = sample_jaccard(y_va[tr], s1_axis_pot_decode(z_tr, d15_tr, proj39, 8, mutex39, pair39, pw, cb, gs1))
                    if j > best_js1:
                        best_js1, best_gs1 = j, gs1
                oof_s1[va] = s1_axis_pot_decode(z_va, d15_va, proj39, 8, mutex39, pair39, pw, cb, best_gs1)

        mac, tail, mic, t1 = eval_ranking(y_va, sigmoid(oof_z), tail_mask)
        print_row(f"{name} [fine39]", y_va, oof_pred, cl_va, labels39, s_max_pam, d_va)
        if has_m15:
            print_row(f"{name} [+S1]", y_va, oof_s1, cl_va, labels39, s_max_pam, d_va)
        print(f"    -> OOF Ranking: MacroAP={mac:.2f}% | Tail18={tail:.2f}% | MicroAP={mic:.2f}% | Top1={t1:.2f}%", flush=True)

    print("\n--- Ablation 1: No-Dedup + 5-Bit Chem + conf_2d + m15kNN + refit ---", flush=True)
    eval_conf2d("A. BLOS62_sw Chem5(1.5)", p_views_c15["BLOSUM62_sw"], True, True, False)
    eval_conf2d("B. W4View Chem5(1.5)", p_w4v_c15, True, True, False)
    eval_conf2d("C. W4View Chem5(2.0)", p_w4v_c20, True, True, False)
    eval_conf2d("D. W4View Chem5(1.5) DAA-safe", p_w4v_c15, True, True, True)

    # Ablation 2: Multi-Channel Fold-Internal BCE Log-Odds Stacker (learns optimal view weights on tr!)
    print("\n--- Ablation 2: 4-Channel Calibrated BCE Log-Odds Stacker (6 Global Scalars, Zero Per-Class DOF) ---", flush=True)
    v_order = ["BLOSUM62_sw", "PAM30_sw", "BioPhys_sw", "BLOSUM62_nw"]
    lg_views = [logit(p_views_c15[k]) for k in v_order]
    oof_st_f39 = np.zeros_like(y_va, dtype=bool)
    oof_st_s1 = np.zeros_like(y_va, dtype=bool)
    oof_st_z = np.zeros((len(y_va), 39), dtype=np.float64)
    lg_k15 = logit(p15_knn_c15) if p15_knn_c15 is not None else None
    fold_ws = []
    for tr, va, c39_tr, c39_va, pw0, cb0, c15_tr, c15_va in fold_plm:
        zv_tr, zv_va = [], []
        for lgv in lg_views:
            a, b0, b1 = fit_prior_aware_bce(lgv[tr], y_va[tr].astype(np.float32), logw39)
            zv_tr.append(a * lgv[tr] + b0 - b1 * logw39[None, :])
            zv_va.append(a * lgv[va] + b0 - b1 * logw39[None, :])
        g_tr = sigmoid(10.0 * (s_gate[tr] - 0.42))
        g_va = sigmoid(10.0 * (s_gate[va] - 0.42))
        params = fit_multiview_bce_weights(c39_tr, zv_tr, y_va[tr], g_tr, l2=1e-3)
        fold_ws.append(np.round(params, 3).tolist())
        z_tr = params[0] * c39_tr + params[-1] + sum(params[1 + j] * g_tr[:, None] * zv_tr[j] for j in range(len(v_order)))
        z_va = params[0] * c39_va + params[-1] + sum(params[1 + j] * g_va[:, None] * zv_va[j] for j in range(len(v_order)))
        pw, cb = fit_pair_and_card_grid(sigmoid(z_tr), y_va[tr], mutex39, pair39, top_m=8)
        oof_st_z[va] = z_va
        oof_st_f39[va] = expected_jaccard_decode(sigmoid(z_va), 8, mutex39, pair39, pw, cb)
        if has_m15:
            a15, b015, b115 = fit_prior_aware_bce(lg_k15[tr], y15_va[tr], logw15)
            zk15_tr = a15 * lg_k15[tr] + b015 - b115 * logw15[None, :]
            zk15_va = a15 * lg_k15[va] + b015 - b115 * logw15[None, :]
            p15 = fit_multiview_bce_weights(c15_tr, [zk15_tr], y15_va[tr], g_tr, l2=1e-3)
            m15_tr = p15[0] * c15_tr + p15[-1] + p15[1] * g_tr[:, None] * zk15_tr
            m15_va = p15[0] * c15_va + p15[-1] + p15[1] * g_va[:, None] * zk15_va
            d15_tr = m15_tr - mutex_implied_axis_logits(z_tr, proj39, labels39)
            d15_va = m15_va - mutex_implied_axis_logits(z_va, proj39, labels39)
            best_gs1, best_js1 = 0.0, -1.0
            for gs1 in (0.0, 0.5, 0.75, 1.0, 1.25):
                j = sample_jaccard(y_va[tr], s1_axis_pot_decode(z_tr, d15_tr, proj39, 8, mutex39, pair39, pw, cb, gs1))
                if j > best_js1:
                    best_js1, best_gs1 = j, gs1
            oof_st_s1[va] = s1_axis_pot_decode(z_va, d15_va, proj39, 8, mutex39, pair39, pw, cb, best_gs1)

    mac, tail, mic, t1 = eval_ranking(y_va, sigmoid(oof_st_z), tail_mask)
    print(f"  Learned fold weights [w_plm, BLO_sw, PAM_sw, Bio_sw, BLO_nw, b]: {fold_ws}", flush=True)
    print_row("E. 4-Ch BCE Stacker [fine39]", y_va, oof_st_f39, cl_va, labels39, s_max_pam, d_va)
    if has_m15:
        print_row("E. 4-Ch BCE Stacker [+S1]", y_va, oof_st_s1, cl_va, labels39, s_max_pam, d_va)
    print(f"    -> OOF Ranking: MacroAP={mac:.2f}% | Tail18={tail:.2f}% | MicroAP={mic:.2f}% | Top1={t1:.2f}%", flush=True)


if __name__ == "__main__":
    main()
