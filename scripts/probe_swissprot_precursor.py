"""Fast-Kill CPU Probe (Gate 1): 90 MB Swiss-Prot Pure-Sequence Precursor Context Coverage Audit.

Zero GPU, zero Test access, zero UniProt annotation/header parsing (pure amino acid strings only).
1. Streams/caches uniprot_sprot.fasta.gz (~90 MB) from ftp.uniprot.org (strictly stripping '>' headers).
2. Finds exact natural precursor matches for v2 Train & Val peptides (L >= 8, L_pre >= L_pep + 15)
   using multiprocessing 8-mer prefix indexing (~5s on 16 CPU cores).
3. Audits hit coverage by length, similarity bucket (<0.50 / 0.50-0.70 / >=0.70), and Tail-18 classes,
   and caches pure-AA flanking windows (+/-64 aa) for instant PLM extraction if coverage passes gate.
"""

import argparse
import gzip
import os
import shutil
import subprocess
import time
import urllib.request
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from mfp_nova.data import PeptideData

SWISSPROT_URLS = (
    "https://rest.uniprot.org/uniprotkb/stream?compressed=true&format=fasta&query=reviewed%3Atrue",
    "https://ftp.ncbi.nlm.nih.gov/blast/db/FASTA/swissprot.gz",
    "https://ftp.ebi.ac.uk/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
    "https://ftp.expasy.org/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
    "https://ftp.uniprot.org/pub/databases/uniprot/current_release/knowledgebase/complete/uniprot_sprot.fasta.gz",
)


def download_with_progress(urls, dst_path, timeout=20, min_mb_s=0.15):
    tmp = dst_path.with_suffix(".part")
    last_err = None
    for url in urls:
        print(f"[Download] Trying {url} ...", flush=True)
        try:
            t0 = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "MFP-Nova/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                last_log = t0
                while True:
                    chunk = resp.read(1 << 19)  # 512 KB
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    now = time.time()
                    elapsed = now - t0
                    rate = done / 1e6 / max(elapsed, 1e-3)
                    if elapsed > 10.0 and rate < min_mb_s:
                        raise TimeoutError(f"too slow ({rate:.2f} MB/s < {min_mb_s:.2f} MB/s)")
                    if now - last_log >= 2.0:
                        pct = f"{done * 100.0 / total:.1f}%" if total else f"{done / 1e6:.1f}MB"
                        print(f"  [Progress] {done / 1e6:.1f} MB ({pct}) | {rate:.2f} MB/s", flush=True)
                        last_log = now
            tmp.replace(dst_path)
            print(f"[Done] Downloaded {dst_path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s", flush=True)
            return
        except Exception as exc:
            last_err = exc
            print(f"  [Warn] Skipping {url}: {exc}", flush=True)
            if tmp.exists():
                tmp.unlink()
    raise RuntimeError(f"All Swiss-Prot mirrors failed/slow: {last_err}")

_G_PREFIX_MAP = None
_G_FLANK = 64


def _init_worker(prefix_map, flank):
    global _G_PREFIX_MAP, _G_FLANK
    _G_PREFIX_MAP = prefix_map
    _G_FLANK = flank


def _scan_chunk(proteins):
    """Scan a list of pure AA protein strings for exact peptide hits with L_pre >= L_pep + 15."""
    pmap = _G_PREFIX_MAP
    flank = _G_FLANK
    hits = {}  # pep_idx -> (window_seq, pep_start, pep_end, pre_len)
    for prot in proteins:
        plen = len(prot)
        if plen < 23:
            continue
        end = plen - 7
        for pos in range(end):
            cands = pmap.get(prot[pos:pos + 8])
            if cands is None:
                continue
            for idx, pep, lpep in cands:
                if plen < lpep + 15 or pos + lpep > plen:
                    continue
                if prot[pos:pos + lpep] == pep:
                    # Prefer precursor with the fullest symmetric flanking context (up to +-flank)
                    left = min(pos, flank)
                    right = min(plen - (pos + lpep), flank)
                    ctx_score = left + right
                    prev = hits.get(idx)
                    if prev is None or ctx_score > prev[4]:
                        w_start = pos - left
                        w_end = pos + lpep + right
                        hits[idx] = (prot[w_start:w_end], left, left + lpep, plen, ctx_score)
    return hits


def read_pure_sequences(fasta_gz):
    """Read pure uppercase AA sequences from gzipped FASTA, strictly discarding all headers."""
    seqs, buf = [], []
    with gzip.open(fasta_gz, "rt", encoding="ascii", errors="ignore") as f:
        for line in f:
            if line.startswith(">"):
                if buf:
                    s = "".join(buf)
                    if len(s) >= 23:
                        seqs.append(s)
                    buf.clear()
            else:
                buf.append(line.strip())
        if buf:
            s = "".join(buf)
            if len(s) >= 23:
                seqs.append(s)
    return seqs


def iter_pure_pack_batches(pack_path, batch_size=250_000):
    """Stream one-sequence-per-line pure AA pack (.txt.zst or .txt.gz) in memory-bounded batches."""
    p = Path(pack_path)
    dec_proc = None
    if p.suffix == ".zst":
        zstd_bin = shutil.which("zstd")
        if zstd_bin:
            dec_proc = subprocess.Popen([zstd_bin, "-dc", str(p)], stdout=subprocess.PIPE, text=True, encoding="ascii", errors="ignore", bufsize=1 << 20)
            stream = dec_proc.stdout
        else:
            import zstandard as zstd
            import io
            stream = io.TextIOWrapper(zstd.ZstdDecompressor().stream_reader(p.open("rb")), encoding="ascii", errors="ignore")
    elif p.suffix == ".gz":
        stream = gzip.open(p, "rt", encoding="ascii", errors="ignore")
    else:
        stream = p.open("rt", encoding="ascii", errors="ignore")

    batch = []
    try:
        for line in stream:
            s = line.strip()
            if len(s) >= 23:
                batch.append(s)
                if len(batch) >= batch_size:
                    yield batch
                    batch = []
        if batch:
            yield batch
    finally:
        if dec_proc is not None:
            dec_proc.stdout.close()
            dec_proc.wait()
        else:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data/therapeutic_2025_v2")
    parser.add_argument("--fasta-gz", default="runs/_cache/uniprot_sprot.fasta.gz")
    parser.add_argument("--extra-pure-pack", default="", help="Optional pure-AA pack (.txt.zst/.txt.gz, e.g. data/uniref50_pure_seq.txt.zst) to fill unmatched peptides")
    parser.add_argument("--sw-cache", default="runs/_cache/v2_val_train_sw_top64.npz")
    parser.add_argument("--out", default="runs/_cache/v2_swissprot_precursors.npz")
    parser.add_argument("--min-len", type=int, default=8)
    parser.add_argument("--flank", type=int, default=64)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    fasta_path = Path(args.fasta_gz)
    fasta_path.parent.mkdir(parents=True, exist_ok=True)
    if not fasta_path.exists():
        download_with_progress(SWISSPROT_URLS, fasta_path, timeout=20, min_mb_s=0.15)
    else:
        print(f"[Cache] Using existing {fasta_path} ({fasta_path.stat().st_size / 1e6:.1f} MB)", flush=True)

    f39 = PeptideData(args.data_root, "fine39")
    tr_idx, va_idx = f39.indices("train"), f39.indices("val")
    all_idx = np.concatenate([tr_idx, va_idx])
    all_rids = f39.rows[all_idx]
    all_seqs = [str(s).strip().upper() for s in f39.sequences[all_idx]]
    n_tr = len(tr_idx)

    # Index eligible peptides (L >= min_len) by 8-mer prefix
    prefix_map = defaultdict(list)
    elig = np.zeros(len(all_seqs), dtype=bool)
    for i, s in enumerate(all_seqs):
        if len(s) >= args.min_len:
            elig[i] = True
            prefix_map[s[:8]].append((i, s, len(s)))
    prefix_map = dict(prefix_map)
    print(f"[Index] Eligible peptides (L>={args.min_len}): {elig.sum()}/{len(all_seqs)} ({len(prefix_map)} unique 8-mer prefixes)", flush=True)

    t0 = time.time()
    proteins = read_pure_sequences(fasta_path)
    print(f"[Load] Loaded {len(proteins):,} pure Swiss-Prot AA sequences (headers stripped) in {time.time() - t0:.1f}s", flush=True)

    t0 = time.time()
    workers = max(1, min(args.workers, os.cpu_count() or 1))
    n_chunks = workers * 4
    chunks = [proteins[i::n_chunks] for i in range(n_chunks)]
    merged = {}
    with Pool(processes=workers, initializer=_init_worker, initargs=(prefix_map, args.flank)) as pool:
        for done_c, part in enumerate(pool.imap_unordered(_scan_chunk, chunks), 1):
            for k, v in part.items():
                if k not in merged or v[4] > merged[k][4]:
                    merged[k] = v
            if done_c % workers == 0 or done_c == n_chunks:
                print(f"  [Scan] {done_c}/{n_chunks} chunks ({time.time() - t0:.1f}s) | hits={len(merged):,}", flush=True)

    if args.extra_pure_pack:
        ep = Path(args.extra_pure_pack)
        if not ep.exists():
            raise FileNotFoundError(f"--extra-pure-pack not found: {ep}")
        unmatched_map = defaultdict(list)
        for i, s in enumerate(all_seqs):
            if len(s) >= args.min_len and i not in merged:
                unmatched_map[s[:8]].append((i, s, len(s)))
        unmatched_map = dict(unmatched_map)
        print(f"[UniRef50] Scanning {ep} for {sum(len(v) for v in unmatched_map.values()):,} remaining unmatched peptides...", flush=True)
        t1 = time.time()
        scanned_m = 0
        with Pool(processes=workers, initializer=_init_worker, initargs=(unmatched_map, args.flank)) as pool:
            # Feed bounded chunks from streaming batches so RAM stays <1 GB
            def _subchunks():
                for batch in iter_pure_pack_batches(ep, batch_size=250_000):
                    nonlocal scanned_m
                    scanned_m += len(batch)
                    step = max(1, len(batch) // workers)
                    for off in range(0, len(batch), step):
                        yield batch[off : off + step]
            for bi, part in enumerate(pool.imap_unordered(_scan_chunk, _subchunks()), 1):
                for k, v in part.items():
                    if k not in merged or v[4] > merged[k][4]:
                        merged[k] = v
                if bi % (workers * 8) == 0:
                    print(f"  [UniRef50] ~{scanned_m/1e6:.1f}M seqs ({time.time()-t1:.1f}s) | total_hits={len(merged):,}", flush=True)
        print(f"[UniRef50] Finished in {time.time()-t1:.1f}s -> total_hits={len(merged):,}", flush=True)

    hit_mask = np.zeros(len(all_seqs), dtype=bool)
    for k in merged:
        hit_mask[k] = True

    tr_hit, va_hit = hit_mask[:n_tr], hit_mask[n_tr:]
    tr_elig, va_elig = elig[:n_tr], elig[n_tr:]
    print("\n=== Swiss-Prot Pure-Sequence Precursor Hit Coverage (v2 fine39, Zero Test Access) ===")
    print(f"  Train: {tr_hit.sum():5d}/{len(tr_hit)} ({tr_hit.mean()*100:5.2f}% all | {tr_hit[tr_elig].mean()*100:5.2f}% of L>={args.min_len})")
    print(f"  Val  : {va_hit.sum():5d}/{len(va_hit)} ({va_hit.mean()*100:5.2f}% all | {va_hit[va_elig].mean()*100:5.2f}% of L>={args.min_len})")

    # Tail-18 vs Head coverage on Val
    y_tr = f39.y[tr_idx].astype(bool)
    y_va = f39.y[va_idx].astype(bool)
    tail_cols = y_tr.sum(axis=0) < 200
    va_has_tail = y_va[:, tail_cols].any(axis=1)
    va_multi = y_va.sum(axis=1) >= 2
    print(f"  Val Tail-18 rows ({va_has_tail.sum():4d}): {va_hit[va_has_tail].mean()*100:5.2f}% hit (vs non-tail {va_hit[~va_has_tail].mean()*100:5.2f}%)")
    print(f"  Val Multi-label  ({va_multi.sum():4d}): {va_hit[va_multi].mean()*100:5.2f}% hit (vs single   {va_hit[~va_multi].mean()*100:5.2f}%)")

    # By similarity bucket if SW cache exists
    sw_path = Path(args.sw_cache)
    if sw_path.exists():
        z = np.load(sw_path, allow_pickle=False)
        if np.array_equal(z["rid_va"], f39.rows[va_idx]):
            s_max = z["pam_sym_sc"][:, 0]
            for lbl, m in [("<0.50 (orphan)", s_max < 0.50), ("0.50-0.70", (s_max >= 0.50) & (s_max < 0.70)), (">=0.70", s_max >= 0.70)]:
                print(f"  Val sim {lbl:15s} ({m.sum():4d}): {va_hit[m].mean()*100:5.2f}% hit")

    # Save matched pure-AA flanking windows for downstream PLM probe
    hit_keys = sorted(merged.keys())
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        row_id=all_rids[hit_keys],
        is_val=np.array([k >= n_tr for k in hit_keys], dtype=bool),
        window_seq=np.array([merged[k][0] for k in hit_keys], dtype=object),
        pep_start=np.array([merged[k][1] for k in hit_keys], dtype=np.int32),
        pep_end=np.array([merged[k][2] for k in hit_keys], dtype=np.int32),
        pre_len=np.array([merged[k][3] for k in hit_keys], dtype=np.int32),
    )
    print(f"[Saved] {out_path} ({len(hit_keys):,} pure-AA precursor windows, zero annotations)", flush=True)


if __name__ == "__main__":
    main()
