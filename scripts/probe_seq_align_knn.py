"""Fast-Kill CPU Probe: Pure Raw-Sequence Local Alignment kNN (Smith-Waterman PAM30 & BLOSUM62).

Zero GPU usage, zero model retraining, zero Test access.
1. Computes exact Gotoh affine-gap Smith-Waterman (PAM30 & BLOSUM62) for Val (8,529) x Train (39,455)
   using auto-selected CPU backend: C OpenMP (Linux gcc -O3 -fopenmp) -> Numba parallel -> error.
2. Evaluates standalone Pure-Alignment kNN on fine39 (v2 Val): Macro-AP, Tail18-AP, Micro-AP, Top-1, 5-Fold OOF StructEJ.
3. If --run-dir exists, evaluates strict 5-Fold Cluster OOF similarity-gated LLR residual fusion
   onto existing PLM logits (both pure fine39 StructEJ and S1 Exact Mutex major15+fine39).
"""

import argparse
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
from mfp_nova.multimodal import function_projection, label_statistics
from probe_stage2b_offline import cluster_folds, fit_prior_aware_bce, logit, sample_jaccard, sigmoid
from probe_stage5_b0 import fit_pair_and_card_grid

# Official NCBI amino acid order (20 standard residues)
NCBI_AA = "ARNDCQEGHILKMFPSTWYV"
AA_TO_IDX = {aa: i for i, aa in enumerate(NCBI_AA)}

# Official NCBI BLOSUM62 (20x20, ARNDCQEGHILKMFPSTWYV), standard gap open=11, extend=1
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

# Official NCBI PAM30 (20x20, ARNDCQEGHILKMFPSTWYV), blastp-short standard gap open=9, extend=1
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

assert np.array_equal(BLOSUM62, BLOSUM62.T), "BLOSUM62 not symmetric"
assert np.array_equal(PAM30, PAM30.T), "PAM30 not symmetric"

_C_SOURCE = r"""
#include <stddef.h>
#include <stdint.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline int sw_gotoh(
    const int8_t *q, int lq,
    const int8_t *t, int lt,
    const int16_t *mat,
    int go, int ge
) {
    int H[128];
    int E[128];
    for (int j = 0; j <= lt; ++j) {
        H[j] = 0;
        E[j] = -1000000;
    }
    int best = 0;
    for (int i = 0; i < lq; ++i) {
        const int16_t *row = mat + ((int)q[i]) * 20;
        int prev_diag = 0;
        int F = -1000000;
        for (int j = 1; j <= lt; ++j) {
            int hj_prev = H[j];
            int sub = prev_diag + (int)row[t[j - 1]];
            int e_open = hj_prev - go;
            int e_ext = E[j] - ge;
            int e_val = (e_open > e_ext) ? e_open : e_ext;
            E[j] = e_val;

            int f_open = H[j - 1] - go;
            int f_ext = F - ge;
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

void sw_topk_batch(
    const int8_t *q_seqs, const int32_t *q_off, const int32_t *q_len, const float *q_self, int nq,
    const int8_t *t_seqs, const int32_t *t_off, const int32_t *t_len, const float *t_self, int nt,
    const int16_t *mat, int go, int ge, int top_k,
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
            si[k] = -1; ss[k] = -1.0f;
            qi_b[k] = -1; qs_b[k] = -1.0f;
        }
        for (int ti = 0; ti < nt; ++ti) {
            int raw = sw_gotoh(q, lq, t_seqs + t_off[ti], t_len[ti], mat, go, ge);
            if (raw <= 0) continue;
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
    """Pack uppercase amino acid strings into flat int8 array + offsets + self scores."""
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
    cc = next((shutil.which(name) for name in ("gcc", "cc", "clang", "x86_64-conda-linux-gnu-gcc") if shutil.which(name)), None)
    if not cc:
        print("  [Warn] No C compiler (gcc/cc/clang) found on PATH.", flush=True)
        return None
    h = hashlib.md5(_C_SOURCE.encode("utf-8")).hexdigest()[:10]
    so_path = Path(tempfile.gettempdir()) / f"mfp_sw_gotoh_{h}.so"
    if not so_path.exists():
        c_path = so_path.with_suffix(".c")
        c_path.write_text(_C_SOURCE, encoding="utf-8")
        cmd = [cc, "-O3", "-fopenmp", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path), "-lm"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  [Warn] C compile failed ({cc}): {res.stderr.strip()}", flush=True)
            return None
    lib = ctypes.CDLL(str(so_path))
    lib.sw_topk_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    return lib


def run_sw_topk(q_seqs_str, t_seqs_str, mat, gap_open, gap_extend, top_k=64, threads=0):
    """Exact Gotoh affine-gap Smith-Waterman Top-K (sym-norm & query-norm)."""
    # NCBI blastp convention: length-1 gap costs gap_open + gap_extend
    go = int(gap_open + gap_extend)
    ge = int(gap_extend)
    q_s, q_o, q_l, q_self = pack_sequences(q_seqs_str, mat)
    t_s, t_o, t_l, t_self = pack_sequences(t_seqs_str, mat)
    nq, nt = len(q_l), len(t_l)
    sym_idx = np.full((nq, top_k), -1, dtype=np.int32)
    sym_sc = np.full((nq, top_k), -1.0, dtype=np.float32)
    qn_idx = np.full((nq, top_k), -1, dtype=np.int32)
    qn_sc = np.full((nq, top_k), -1.0, dtype=np.float32)

    if threads > 0:
        os.environ["OMP_NUM_THREADS"] = str(threads)

    lib = _compile_c_backend()
    if lib is not None:
        print(f"  [Backend] C OpenMP (gcc -O3 -fopenmp, nq={nq}, nt={nt}, top_k={top_k})", flush=True)
        t0 = time.time()
        mat_c = np.ascontiguousarray(mat, dtype=np.int16)
        lib.sw_topk_batch(
            q_s.ctypes.data, q_o.ctypes.data, q_l.ctypes.data, q_self.ctypes.data, nq,
            t_s.ctypes.data, t_o.ctypes.data, t_l.ctypes.data, t_self.ctypes.data, nt,
            mat_c.ctypes.data, go, ge, top_k,
            sym_idx.ctypes.data, sym_sc.ctypes.data, qn_idx.ctypes.data, qn_sc.ctypes.data,
        )
        print(f"  [Done] C OpenMP finished in {time.time() - t0:.1f}s", flush=True)
        return sym_idx, sym_sc, qn_idx, qn_sc

    # Fallback: Numba parallel CPU (Windows local or systems without gcc)
    from numba import njit, prange, set_num_threads
    if threads > 0:
        set_num_threads(threads)
    print(f"  [Backend] Numba parallel CPU (nq={nq}, nt={nt}, top_k={top_k})", flush=True)

    @njit(parallel=True, fastmath=False)
    def _numba_sw(q_s, q_o, q_l, q_self, t_s, t_o, t_l, t_self, mat_2d, go_c, ge_c, k_val,
                  o_si, o_ss, o_qi, o_qs):
        n_q = len(q_l)
        n_t = len(t_l)
        for qi in prange(n_q):
            qo = q_o[qi]
            lq = q_l[qi]
            sq = q_self[qi]
            inv_sq = 1.0 / sq if sq > 0.0 else 0.0
            inv_sqrt_sq = 1.0 / np.sqrt(sq) if sq > 0.0 else 0.0
            H = np.zeros(128, dtype=np.int32)
            E = np.zeros(128, dtype=np.int32)
            for ti in range(n_t):
                to = t_o[ti]
                lt = t_l[ti]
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
                        e_open = hj_prev - go_c
                        e_ext = E[j] - ge_c
                        e_val = e_open if e_open > e_ext else e_ext
                        E[j] = e_val
                        f_open = H[j - 1] - go_c
                        f_ext = F - ge_c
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
                if best <= 0:
                    continue
                fraw = np.float32(best)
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
    _numba_sw(q_s, q_o, q_l, q_self, t_s, t_o, t_l, t_self, mat, go, ge, top_k,
              sym_idx, sym_sc, qn_idx, qn_sc)
    print(f"  [Done] Numba finished in {time.time() - t0:.1f}s", flush=True)
    return sym_idx, sym_sc, qn_idx, qn_sc


def knn_probabilities(nbr_idx, nbr_sc, y_train, prior, top_k=32, tau=12.0, alpha0=1.0, min_score=0.0):
    """Compute kernel-weighted posterior probabilities P_knn(y_c=1 | q) with prior smoothing."""
    idx = nbr_idx[:, :top_k]
    sc = nbr_sc[:, :top_k].astype(np.float64)
    valid = (idx >= 0) & (sc >= float(min_score))
    safe_idx = np.where(valid, idx, 0)
    # Shift by per-row max valid score for numerical stability, scaled by exp(tau * (sc - 1.0))
    w = np.where(valid, np.exp(float(tau) * (sc - 1.0)), 0.0)  # (N, K), in (0, 1]
    y_nbr = y_train[safe_idx].astype(np.float64)  # (N, K, C)
    num = np.einsum("nk,nkc->nc", w, y_nbr) + float(alpha0) * prior[None, :]
    den = w.sum(axis=1, keepdims=True) + float(alpha0)
    return np.clip(num / np.maximum(den, 1e-12), 1e-6, 1.0 - 1e-6)


def eval_ranking(y_true, probs, tail_mask):
    y = np.asarray(y_true, dtype=bool)
    p = np.asarray(probs, dtype=np.float64)
    aps = np.array([average_precision_score(y[:, c], p[:, c]) if y[:, c].any() else np.nan for c in range(y.shape[1])])
    macro_ap = float(np.nanmean(aps)) * 100.0
    tail_ap = float(np.nanmean(aps[tail_mask])) * 100.0
    micro_ap = float(average_precision_score(y.ravel(), p.ravel())) * 100.0
    top1 = float(y[np.arange(len(y)), p.argmax(axis=1)].mean()) * 100.0
    return macro_ap, tail_ap, micro_ap, top1


def mutex_implied_axis_logits(cal_logits_39, proj_39x15, labels39):
    """Exact Boltzmann mutex-consistent implied axis logit log(exp(z_unk) + prod(1+exp(z_sub)) - 1)."""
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
        # log(prod(1 + exp(z_c))) = sum(softplus(z_c))
        log_prod = np.sum(np.logaddexp(0.0, z[:, sub]), axis=1)
        # log(prod(1 + exp(z_c)) - 1) = log_prod + log(1 - exp(-log_prod))
        log_sub_any = log_prod + np.log(np.maximum(1.0 - np.exp(-np.maximum(log_prod, 1e-12)), 1e-12))
        if unk:
            out[:, ax] = np.logaddexp(z[:, unk[0]], log_sub_any)
        else:
            out[:, ax] = log_sub_any
    return out


def s1_axis_pot_decode(cal_logits_39, delta_15, proj_39x15, top_m=8, mutex_matrix=None,
                       pair_matrix=None, pair_weight=0.0, card_bias=0.0, gamma_s1=0.0):
    """Exact S1 Factor-Graph Axis-Indicator Potential Expected Jaccard Decoder."""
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
    label_axis = np.argmax(proj_39x15, axis=1)  # (39,)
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
            # axis indicator I[S \cap a != empty] for each state s
            ax_b = label_axis[idx_b]  # (B, M)
            # One-hot (B, M, 15) -> (B, 256, 15) indicator > 0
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


def print_row(name, y_val, pred, clusters_val, labels, s_max=None):
    no1272 = clusters_val != 1272
    j_all = sample_jaccard(y_val, pred)
    j_no = sample_jaccard(y_val[no1272], pred[no1272])
    bio = partial_label_bio_eval(y_val, pred, labels)
    extra = ""
    if s_max is not None:
        b1 = s_max < 0.50
        b2 = (s_max >= 0.50) & (s_max < 0.70)
        b3 = s_max >= 0.70
        extra = (f" | <0.5={sample_jaccard(y_val[b1], pred[b1]):5.2f}%"
                 f" 0.5-0.7={sample_jaccard(y_val[b2], pred[b2]):5.2f}%"
                 f" >=0.7={sample_jaccard(y_val[b3], pred[b3]):5.2f}%")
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
    parser.add_argument("--run-dir", default="runs/v2_final_3seed_cos65_20261204_110739")
    parser.add_argument("--extra-val-npz", nargs="*", default=[],
                        help="Optional additional fine39 best_validation.npz paths to blend into PLM baseline")
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()

    f39 = PeptideData(args.data_root, "fine39")
    tr39, va39 = f39.indices("train"), f39.indices("val")
    labels39 = list(f39.labels)
    y_tr = f39.y[tr39].astype(bool)
    y_va = f39.y[va39].astype(bool)
    cl_va = np.asarray(f39.clusters[va39])
    rid_tr, rid_va = f39.rows[tr39], f39.rows[va39]

    pos_cnt = y_tr.sum(axis=0)
    tail_mask = pos_cnt < 200
    prior = (pos_cnt.astype(np.float64) + 0.5) / (len(y_tr) + 1.0)
    st39 = label_statistics(f39.y[tr39], f39.clusters[tr39], labels39)
    logw39 = np.log(np.maximum(np.asarray(st39["positive_weights"], dtype=np.float64), 1e-6))
    mutex39 = granularity_mutex_matrix(labels39)
    pair39 = compute_train_pair_coupling(f39.y[tr39], mutex_matrix=mutex39, smoothing=25.0, clip=4.0)
    proj39 = np.asarray(function_projection(labels39, "fine39"), dtype=bool)

    cache_path = Path(args.cache)
    if cache_path.exists():
        print(f"[Cache] Loading {cache_path}", flush=True)
        z = np.load(cache_path, allow_pickle=False)
        if not np.array_equal(z["rid_va"], rid_va) or not np.array_equal(z["rid_tr"], rid_tr):
            raise ValueError("Alignment cache row_id mismatch; delete cache and recompute")
        pam_si, pam_ss = z["pam_sym_idx"], z["pam_sym_sc"]
        pam_qi, pam_qs = z["pam_qn_idx"], z["pam_qn_sc"]
        blo_si, blo_ss = z["blo_sym_idx"], z["blo_sym_sc"]
        blo_qi, blo_qs = z["blo_qn_idx"], z["blo_qn_sc"]
    else:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        q_seqs = f39.sequences[va39]
        t_seqs = f39.sequences[tr39]
        print(f"[Step 1/2] Exact Smith-Waterman PAM30 (go=9, ge=1) Val({len(q_seqs)}) x Train({len(t_seqs)})...", flush=True)
        pam_si, pam_ss, pam_qi, pam_qs = run_sw_topk(q_seqs, t_seqs, PAM30, 9, 1, top_k=args.top_k, threads=args.threads)
        print(f"[Step 2/2] Exact Smith-Waterman BLOSUM62 (go=11, ge=1) Val({len(q_seqs)}) x Train({len(t_seqs)})...", flush=True)
        blo_si, blo_ss, blo_qi, blo_qs = run_sw_topk(q_seqs, t_seqs, BLOSUM62, 11, 1, top_k=args.top_k, threads=args.threads)
        np.savez_compressed(
            cache_path, rid_va=rid_va, rid_tr=rid_tr,
            pam_sym_idx=pam_si, pam_sym_sc=pam_ss, pam_qn_idx=pam_qi, pam_qn_sc=pam_qs,
            blo_sym_idx=blo_si, blo_sym_sc=blo_ss, blo_qn_idx=blo_qi, blo_qn_sc=blo_qs,
        )
        print(f"[Saved] {cache_path} ({cache_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    s_max_pam = pam_ss[:, 0]
    s_max_blo = blo_ss[:, 0]
    print("\n=== [Part A] Standalone Pure-Alignment kNN on fine39 (v2 Val, 0 PLM, 0 GPU) ===", flush=True)
    print(f"  PAM30_sym top1 coverage: >=0.70: {(s_max_pam>=0.70).mean()*100:.1f}% | 0.50-0.70: {((s_max_pam>=0.50)&(s_max_pam<0.70)).mean()*100:.1f}% | <0.50: {(s_max_pam<0.50).mean()*100:.1f}%")
    print(f"  BLOS62_sym top1 coverage: >=0.70: {(s_max_blo>=0.70).mean()*100:.1f}% | 0.50-0.70: {((s_max_blo>=0.50)&(s_max_blo<0.70)).mean()*100:.1f}% | <0.50: {(s_max_blo<0.50).mean()*100:.1f}%")

    channels = {
        "PAM30_sym": (pam_si, pam_ss),
        "PAM30_qnorm": (pam_qi, pam_qs),
        "BLOSUM62_sym": (blo_si, blo_ss),
        "BLOSUM62_qnorm": (blo_qi, blo_qs),
    }
    best_probs = {}
    for cname, (ni, ns) in channels.items():
        best_score, best_cfg, best_p = -1.0, None, None
        for k_use in (16, 32, 64):
            for tau in (6.0, 10.0, 16.0):
                for a0 in (0.1, 0.3, 0.5, 1.0):
                    p = knn_probabilities(ni, ns, y_tr, prior, top_k=k_use, tau=tau, alpha0=a0)
                    mac, tail, mic, t1 = eval_ranking(y_va, p, tail_mask)
                    if mac + mic > best_score:
                        best_score = mac + mic
                        best_cfg = (k_use, tau, a0, mac, tail, mic, t1)
                        best_p = p
        k_use, tau, a0, mac, tail, mic, t1 = best_cfg
        best_probs[cname] = best_p
        print(f"  {cname:16s} (K={k_use:2d}, tau={tau:4.1f}, a0={a0:3.1f}) | MacroAP={mac:6.2f}% | Tail18AP={tail:6.2f}% | MicroAP={mic:6.2f}% | Top1={t1:6.2f}%", flush=True)

    # Fixed, non-Val-tuned blend for strict leak-free 5-fold OOF evaluation
    p_knn_fixed = (
        knn_probabilities(blo_si, blo_ss, y_tr, prior, top_k=32, tau=10.0, alpha0=0.3)
        + knn_probabilities(pam_si, pam_ss, y_tr, prior, top_k=32, tau=10.0, alpha0=0.3)
        + 0.5 * knn_probabilities(pam_qi, pam_qs, y_tr, prior, top_k=32, tau=10.0, alpha0=0.3)
    ) / 2.5
    mac, tail, mic, t1 = eval_ranking(y_va, p_knn_fixed, tail_mask)
    print(f"  {'AlignBlend(fixed)':16s} (K=32, tau=10.0, a0=0.3) | MacroAP={mac:6.2f}% | Tail18AP={tail:6.2f}% | MicroAP={mic:6.2f}% | Top1={t1:6.2f}%", flush=True)

    # Standalone 5-fold OOF StructEJ for AlignBlend
    folds = cluster_folds(cl_va, k=5, seed=42)
    lg_knn_all = logit(p_knn_fixed)
    oof_knn_pred = np.zeros_like(y_va, dtype=bool)
    for f in range(5):
        tr, va = folds != f, folds == f
        a, b0, b1 = fit_prior_aware_bce(lg_knn_all[tr], y_va[tr].astype(np.float32), logw39)
        cal_tr = a * lg_knn_all[tr] + b0 - b1 * logw39[None, :]
        cal_va = a * lg_knn_all[va] + b0 - b1 * logw39[None, :]
        pw, cb = fit_pair_and_card_grid(sigmoid(cal_tr), y_va[tr], mutex39, pair39, top_m=8)
        oof_knn_pred[va] = expected_jaccard_decode(sigmoid(cal_va), top_m=8, mutex_matrix=mutex39,
                                                   pair_matrix=pair39, pair_weight=pw, card_bias=cb)
    print_row("Standalone AlignBlend StructEJ", y_va, oof_knn_pred, cl_va, labels39, s_max=s_max_pam)

    # Part B: Gated Residual Fusion onto PLM run-dir if available
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        print(f"\n[Info] --run-dir {run_dir} not found locally; run on V100 with --run-dir to execute Part B (PLM+kNN OOF fusion).", flush=True)
        return

    print(f"\n=== [Part B] Strict 5-Fold OOF Gated Residual Fusion on {run_dir.name} ===", flush=True)
    probs39, rid39 = load_seed_probs(run_dir, "fine39")
    if not np.array_equal(rid39, rid_va):
        raise ValueError("fine39 Val row_id mismatch")
    for xp in args.extra_val_npz:
        with np.load(xp, allow_pickle=False) as z:
            if not np.array_equal(z["row_id"], rid_va):
                raise ValueError(f"row_id mismatch in {xp}")
            probs39.append(np.asarray(z["probabilities"], dtype=np.float64))
    print(f"  Loaded {len(probs39)} fine39 Val probability arrays.", flush=True)

    # Optional major15 S1 Exact Mutex
    has_m15 = (run_dir / "major15_s42").exists()
    lg15_list = None
    if has_m15:
        m15 = PeptideData(args.data_root, "major15")
        tr15, va15 = m15.indices("train"), m15.indices("val")
        st15 = label_statistics(m15.y[tr15], m15.clusters[tr15], list(m15.labels))
        logw15 = np.log(np.maximum(np.asarray(st15["positive_weights"], dtype=np.float64), 1e-6))
        probs15, rid15 = load_seed_probs(run_dir, "major15")
        m15_pos = {int(r): i for i, r in enumerate(rid15)}
        align15 = np.array([m15_pos[int(r)] for r in rid39], dtype=np.int64)
        y15_va = m15.y[va15][align15].astype(np.float32)
        lg15_list = [logit(p[align15]) for p in probs15]

    lg39_list = [logit(p) for p in probs39]
    llr_knn = logit(p_knn_fixed) - logit(prior)[None, :]  # (N, 39) Log-Likelihood Ratio evidence
    s_gate_feat = 0.5 * (s_max_pam + s_max_blo)

    oof_plm_cal = np.zeros_like(probs39[0], dtype=np.float64)
    oof_fused_cal = np.zeros_like(probs39[0], dtype=np.float64)
    oof_pred_base = np.zeros_like(y_va, dtype=bool)
    oof_pred_lin = np.zeros_like(y_va, dtype=bool)
    oof_pred_gate = np.zeros_like(y_va, dtype=bool)
    oof_pred_s1_base = np.zeros_like(y_va, dtype=bool)
    oof_pred_s1_gate = np.zeros_like(y_va, dtype=bool)
    fold_best_gate = []

    for f in range(5):
        tr, va = folds != f, folds == f
        c39_tr = np.zeros((tr.sum(), len(labels39)), dtype=np.float64)
        c39_va = np.zeros((va.sum(), len(labels39)), dtype=np.float64)
        for lg in lg39_list:
            a, b0, b1 = fit_prior_aware_bce(lg[tr], y_va[tr].astype(np.float32), logw39)
            c39_tr += (a * lg[tr] + b0 - b1 * logw39[None, :]) / len(lg39_list)
            c39_va += (a * lg[va] + b0 - b1 * logw39[None, :]) / len(lg39_list)
        oof_plm_cal[va] = c39_va

        pw, cb = fit_pair_and_card_grid(sigmoid(c39_tr), y_va[tr], mutex39, pair39, top_m=8)
        oof_pred_base[va] = expected_jaccard_decode(sigmoid(c39_va), top_m=8, mutex_matrix=mutex39,
                                                    pair_matrix=pair39, pair_weight=pw, card_bias=cb)

        # 1) Linear LLR residual (1 scalar gamma, fitted strictly on tr)
        best_g, best_j = 0.0, -1.0
        for g in (0.0, 0.03, 0.06, 0.10, 0.15, 0.22, 0.30):
            pred_tr = expected_jaccard_decode(sigmoid(c39_tr + g * llr_knn[tr]), top_m=8,
                                              mutex_matrix=mutex39, pair_matrix=pair39, pair_weight=pw, card_bias=cb)
            j = sample_jaccard(y_va[tr], pred_tr)
            if j > best_j:
                best_j, best_g = j, g
        oof_pred_lin[va] = expected_jaccard_decode(sigmoid(c39_va + best_g * llr_knn[va]), top_m=8,
                                                   mutex_matrix=mutex39, pair_matrix=pair39, pair_weight=pw, card_bias=cb)

        # 2) Similarity-gated LLR residual (2 scalars: gamma, s0 with fixed kappa=12.0, fitted strictly on tr)
        best_cfg, best_j = (0.0, 0.55), -1.0
        for s0 in (0.45, 0.55, 0.65, 0.72):
            gate_tr = sigmoid(12.0 * (s_gate_feat[tr] - s0))[:, None]
            for g in (0.0, 0.05, 0.10, 0.18, 0.28, 0.40):
                z_tr = c39_tr + g * gate_tr * llr_knn[tr]
                pred_tr = expected_jaccard_decode(sigmoid(z_tr), top_m=8, mutex_matrix=mutex39,
                                                  pair_matrix=pair39, pair_weight=pw, card_bias=cb)
                j = sample_jaccard(y_va[tr], pred_tr)
                if j > best_j:
                    best_j, best_cfg = j, (g, s0)
        g_opt, s0_opt = best_cfg
        fold_best_gate.append((g_opt, s0_opt))
        gate_tr = sigmoid(12.0 * (s_gate_feat[tr] - s0_opt))[:, None]
        gate_va = sigmoid(12.0 * (s_gate_feat[va] - s0_opt))[:, None]
        z_fused_tr = c39_tr + g_opt * gate_tr * llr_knn[tr]
        z_fused_va = c39_va + g_opt * gate_va * llr_knn[va]
        oof_fused_cal[va] = z_fused_va
        oof_pred_gate[va] = expected_jaccard_decode(sigmoid(z_fused_va), top_m=8, mutex_matrix=mutex39,
                                                    pair_matrix=pair39, pair_weight=pw, card_bias=cb)

        # 3) S1 Exact Mutex (major15 + fine39) without vs with gated kNN
        if has_m15:
            c15_tr = np.zeros((tr.sum(), 15), dtype=np.float64)
            c15_va = np.zeros((va.sum(), 15), dtype=np.float64)
            for lg in lg15_list:
                a, b0, b1 = fit_prior_aware_bce(lg[tr], y15_va[tr], logw15)
                c15_tr += (a * lg[tr] + b0 - b1 * logw15[None, :]) / len(lg15_list)
                c15_va += (a * lg[va] + b0 - b1 * logw15[None, :]) / len(lg15_list)
            d15_base_tr = c15_tr - mutex_implied_axis_logits(c39_tr, proj39, labels39)
            d15_base_va = c15_va - mutex_implied_axis_logits(c39_va, proj39, labels39)
            best_gs1, best_js1 = 0.0, -1.0
            for gs1 in (0.0, 0.5, 0.75, 1.0, 1.25):
                p_tr = s1_axis_pot_decode(c39_tr, d15_base_tr, proj39, 8, mutex39, pair39, pw, cb, gs1)
                j = sample_jaccard(y_va[tr], p_tr)
                if j > best_js1:
                    best_js1, best_gs1 = j, gs1
            oof_pred_s1_base[va] = s1_axis_pot_decode(c39_va, d15_base_va, proj39, 8, mutex39, pair39, pw, cb, best_gs1)

            d15_f_tr = c15_tr - mutex_implied_axis_logits(z_fused_tr, proj39, labels39)
            d15_f_va = c15_va - mutex_implied_axis_logits(z_fused_va, proj39, labels39)
            best_gs1f, best_js1f = 0.0, -1.0
            for gs1 in (0.0, 0.5, 0.75, 1.0, 1.25):
                p_tr = s1_axis_pot_decode(z_fused_tr, d15_f_tr, proj39, 8, mutex39, pair39, pw, cb, gs1)
                j = sample_jaccard(y_va[tr], p_tr)
                if j > best_js1f:
                    best_js1f, best_gs1f = j, gs1
            oof_pred_s1_gate[va] = s1_axis_pot_decode(z_fused_va, d15_f_va, proj39, 8, mutex39, pair39, pw, cb, best_gs1f)

    m0, t0, mi0, top0 = eval_ranking(y_va, sigmoid(oof_plm_cal), tail_mask)
    m1, t1, mi1, top1 = eval_ranking(y_va, sigmoid(oof_fused_cal), tail_mask)
    print(f"  Ranking PLM Base  : MacroAP={m0:6.2f}% | Tail18AP={t0:6.2f}% | MicroAP={mi0:6.2f}% | Top1={top0:6.2f}%")
    print(f"  Ranking PLM + kNN : MacroAP={m1:6.2f}% ({m1-m0:+.2f}) | Tail18AP={t1:6.2f}% ({t1-t0:+.2f}) | MicroAP={mi1:6.2f}% ({mi1-mi0:+.2f}) | Top1={top1:6.2f}% ({top1-top0:+.2f})")
    print(f"  Selected fold (gamma, s0): {fold_best_gate}\n")
    print_row("0. PLM Base StructEJ", y_va, oof_pred_base, cl_va, labels39, s_max=s_max_pam)
    print_row("1. PLM + Linear Align-kNN", y_va, oof_pred_lin, cl_va, labels39, s_max=s_max_pam)
    print_row("2. PLM + Gated Align-kNN", y_va, oof_pred_gate, cl_va, labels39, s_max=s_max_pam)
    if has_m15:
        print_row("3. S1 ExactMutex Base", y_va, oof_pred_s1_base, cl_va, labels39, s_max=s_max_pam)
        print_row("4. S1 ExactMutex + Gated kNN", y_va, oof_pred_s1_gate, cl_va, labels39, s_max=s_max_pam)


if __name__ == "__main__":
    main()
