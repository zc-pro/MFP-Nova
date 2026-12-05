"""Download UniRef50 FASTA with auto-mirror selection + resume, then stream-strip headers into a lightweight pure-AA pack.

Zero GPU usage, minimal CPU (1-2 threads), safe for overnight `nohup`.
1. Benchmarks EBI / Expasy / UniProt mirrors (6s each) and picks the fastest URL.
2. Downloads `uniref50.fasta.gz` using `curl -C -` (resumable across disconnects).
3. Streams `gzip -dc` -> drops all `>` header lines -> joins lines -> keeps `len(seq) >= 23`
   -> writes one pure uppercase AA sequence per line into `.txt.zst` (if zstd exists) or `.txt.gz`.
4. Deletes raw `uniref50.fasta.gz` after verifying the clean pack (>=40M sequences).
"""

import argparse
import gzip
import os
import shutil
import subprocess
import time
from pathlib import Path

MIRRORS = (
    "https://hf-mirror.com/datasets/brineylab/uniref50/resolve/main/uniref50.fasta.gz",
    "https://rest.uniprot.org/uniref/stream?compressed=true&format=fasta&query=identity:0.5",
    "https://ftp.ebi.ac.uk/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz",
    "https://ftp.expasy.org/databases/uniprot/uniref/uniref50/uniref50.fasta.gz",
    "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz",
)


def pick_fastest_mirror(probe_secs=6):
    best_url, best_spd = MIRRORS[0], -1.0
    for url in MIRRORS:
        cmd = ["curl", "-L", "-s", "--max-time", str(probe_secs), "-w", "%{speed_download}", "-o", "/dev/null", url]
        res = subprocess.run(cmd, capture_output=True, text=True)
        try:
            spd = float(res.stdout.strip() or 0.0) / 1e6
        except ValueError:
            spd = 0.0
        print(f"  [Probe] {spd:5.2f} MB/s | {url}", flush=True)
        if spd > best_spd:
            best_spd, best_url = spd, url
    print(f"[Selected] {best_url} ({best_spd:.2f} MB/s)", flush=True)
    return best_url


def download_resumable(url, dst_path):
    part = dst_path.with_suffix(dst_path.suffix + ".part")
    is_stream = "/stream?" in url
    for attempt in range(1, 31):
        print(f"[Download] Attempt {attempt}/30 -> {part}", flush=True)
        cmd = ["curl", "-L"]
        if not is_stream:
            cmd.extend(["-C", "-"])
        elif part.exists():
            part.unlink()
        cmd.extend([
            "--fail",
            "--connect-timeout", "30",
            "--speed-limit", "30000", "--speed-time", "90",
            "-o", str(part), url,
        ])
        res = subprocess.run(cmd)
        if res.returncode == 0 and part.exists() and part.stat().st_size > 1_000_000_000:
            part.replace(dst_path)
            print(f"[Downloaded] {dst_path} ({dst_path.stat().st_size / 1e9:.2f} GB)", flush=True)
            return
        print(f"  [Retry] curl exited {res.returncode}; sleeping 15s before resume...", flush=True)
        time.sleep(15)
    raise RuntimeError("UniRef50 download did not complete after 30 resume attempts")


def stream_strip_to_pack(raw_gz, out_dir, min_len=23):
    zstd = shutil.which("zstd")
    pigz = shutil.which("pigz")
    if zstd:
        out_path = out_dir / "uniref50_pure_seq.txt.zst"
        enc_cmd = [zstd, "-T2", "-6", "-q", "-o", str(out_path)]
    elif pigz:
        out_path = out_dir / "uniref50_pure_seq.txt.gz"
        enc_cmd = [pigz, "-p", "2", "-6"]
    else:
        out_path = out_dir / "uniref50_pure_seq.txt.gz"
        enc_cmd = None

    print(f"[Strip] Streaming {raw_gz} -> {out_path} (min_len={min_len}, headers stripped)...", flush=True)
    t0 = time.time()
    kept, total = 0, 0
    buf = []

    if enc_cmd is not None and zstd:
        proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=1 << 20)
        writer = proc.stdin
        out_fh = None
    elif enc_cmd is not None and pigz:
        out_fh = out_path.open("wb")
        proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=out_fh, bufsize=1 << 20)
        writer = proc.stdin
    else:
        proc = None
        out_fh = gzip.open(out_path, "wb", compresslevel=6)
        writer = out_fh

    # Use system gzip -dc for fast decompression when available
    gzip_bin = shutil.which("gzip")
    if gzip_bin:
        dec_proc = subprocess.Popen([gzip_bin, "-dc", str(raw_gz)], stdout=subprocess.PIPE, bufsize=1 << 20)
        stream = dec_proc.stdout
    else:
        dec_proc = None
        stream = gzip.open(raw_gz, "rb")

    try:
        for raw_line in stream:
            if raw_line.startswith(b">"):
                if buf:
                    total += 1
                    seq = b"".join(buf)
                    if len(seq) >= min_len:
                        writer.write(seq + b"\n")
                        kept += 1
                    buf.clear()
                    if total % 5_000_000 == 0:
                        print(f"  [Strip] {total/1e6:5.1f}M scanned | {kept/1e6:5.1f}M kept ({time.time()-t0:.0f}s)", flush=True)
            else:
                buf.append(raw_line.strip())
        if buf:
            total += 1
            seq = b"".join(buf)
            if len(seq) >= min_len:
                writer.write(seq + b"\n")
                kept += 1
    finally:
        if dec_proc is not None:
            dec_proc.stdout.close()
            dec_proc.wait()
        else:
            stream.close()
        writer.close()
        if proc is not None:
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"Compressor exited with code {rc}")
        if out_fh is not None and proc is not None:
            out_fh.close()

    sz_gb = out_path.stat().st_size / 1e9
    print(f"[Done] {out_path}: {kept:,}/{total:,} pure sequences | {sz_gb:.2f} GB in {time.time()-t0:.1f}s", flush=True)
    if kept < 40_000_000:
        raise RuntimeError(f"Unexpectedly low UniRef50 sequence count ({kept:,}); keeping raw file for inspection")
    return out_path


def build_from_hf_mirror(out_dir, repo_id="LiteFold/UniRef50", min_len=23):
    """Download UniRef50 FASTA.zst (or Parquet) shards from hf-mirror.com, strip headers/metadata -> pure AA pack."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi(endpoint=os.environ["HF_ENDPOINT"])
    files = sorted(api.list_repo_files(repo_id=repo_id, repo_type="dataset"))
    zst_shards = [f for f in files if f.endswith(".fasta.zst")]
    pq_shards = [f for f in files if f.endswith(".parquet")]
    zstd_bin = shutil.which("zstd")

    if zst_shards and zstd_bin:
        shards = zst_shards
        mode = "fasta_zst"
    elif pq_shards:
        shards = pq_shards
        mode = "parquet"
    else:
        raise RuntimeError(f"No supported shards in {repo_id} (zst={len(zst_shards)}, zstd_bin={bool(zstd_bin)}, pq={len(pq_shards)})")

    print(f"[HF-Mirror] {repo_id} ({os.environ['HF_ENDPOINT']}): {len(shards)} {mode} shards", flush=True)
    if zstd_bin:
        out_path = out_dir / "uniref50_pure_seq.txt.zst"
        enc_proc = subprocess.Popen([zstd_bin, "-T2", "-6", "-q", "-o", str(out_path)], stdin=subprocess.PIPE, bufsize=1 << 20)
        writer, out_fh = enc_proc.stdin, None
    else:
        out_path = out_dir / "uniref50_pure_seq.txt.gz"
        enc_proc, out_fh = None, gzip.open(out_path, "wb", compresslevel=6)
        writer = out_fh

    tmp_dir = out_dir / "_hf_uniref50_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kept, total = 0, 0
    try:
        for si, fname in enumerate(shards, 1):
            ts = time.time()
            local_p = Path(hf_hub_download(repo_id=repo_id, filename=fname, repo_type="dataset", local_dir=str(tmp_dir)))
            dl_s = max(time.time() - ts, 1e-3)
            sz_mb = local_p.stat().st_size / 1e6
            if mode == "fasta_zst":
                dec = subprocess.Popen([zstd_bin, "-dc", str(local_p)], stdout=subprocess.PIPE, bufsize=1 << 20)
                buf = []
                for raw_line in dec.stdout:
                    if raw_line.startswith(b">"):
                        if buf:
                            total += 1
                            seq = b"".join(buf)
                            if len(seq) >= min_len:
                                writer.write(seq + b"\n")
                                kept += 1
                            buf.clear()
                    else:
                        buf.append(raw_line.strip())
                if buf:
                    total += 1
                    seq = b"".join(buf)
                    if len(seq) >= min_len:
                        writer.write(seq + b"\n")
                        kept += 1
                dec.stdout.close()
                dec.wait()
            else:
                import pyarrow.parquet as pq
                tbl = pq.read_table(local_p)
                col_name = next((c for c in ("sequence", "seq", "text") if c in tbl.column_names), None)
                if col_name is None:
                    raise ValueError(f"Cannot find sequence column in {tbl.column_names}")
                for s in tbl[col_name].to_pylist():
                    if not s:
                        continue
                    total += 1
                    sb = str(s).strip().upper().encode("ascii", errors="ignore")
                    if len(sb) >= min_len:
                        writer.write(sb + b"\n")
                        kept += 1
            local_p.unlink(missing_ok=True)
            print(f"  [Shard {si}/{len(shards)}] {sz_mb:.1f} MB @ {sz_mb/dl_s:.2f} MB/s | total={total/1e6:.2f}M kept={kept/1e6:.2f}M ({time.time()-t0:.0f}s)", flush=True)
    finally:
        writer.close()
        if enc_proc is not None:
            rc = enc_proc.wait()
            if rc != 0:
                raise RuntimeError(f"zstd exited {rc}")
        if out_fh is not None:
            out_fh.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)

    sz_gb = out_path.stat().st_size / 1e9
    print(f"[Done] {out_path}: {kept:,}/{total:,} pure sequences | {sz_gb:.2f} GB in {time.time()-t0:.1f}s", flush=True)
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default="runs/_cache")
    parser.add_argument("--source", choices=("hf", "ftp"), default="hf")
    parser.add_argument("--hf-repo", default="LiteFold/UniRef50")
    parser.add_argument("--min-len", type=int, default=23)
    parser.add_argument("--keep-raw", action="store_true")
    parser.add_argument("--url", default="", help="Optional fixed mirror URL (skip 6s mirror benchmark)")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.source == "hf":
        build_from_hf_mirror(out_dir, repo_id=args.hf_repo, min_len=args.min_len)
        return

    raw_gz = out_dir / "uniref50.fasta.gz"

    if not raw_gz.exists():
        url = args.url or pick_fastest_mirror(probe_secs=6)
        download_resumable(url, raw_gz)
    else:
        print(f"[Cache] Using existing {raw_gz} ({raw_gz.stat().st_size / 1e9:.2f} GB)", flush=True)

    stream_strip_to_pack(raw_gz, out_dir, min_len=args.min_len)
    if not args.keep_raw:
        raw_gz.unlink(missing_ok=True)
        print(f"[Cleanup] Removed raw {raw_gz} to save disk space.", flush=True)


if __name__ == "__main__":
    main()
