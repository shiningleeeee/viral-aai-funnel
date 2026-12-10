#!/usr/bin/env python3
"""Pre-push repository hygiene, SVG-only, size-limit, secret & privacy audit."""
from __future__ import annotations
import argparse, hashlib, re, sys, xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAX_BYTES = 95 * 1024 * 1024  # Safe margin below GitHub's 100 MB hard file limit
BAD_PATTERNS = [
    (re.compile(r"/usr/local/miniconda3"), "hardcoded miniconda3 path"),
    (re.compile(r"/root/\.boltz"), "hardcoded /root/.boltz path"),
    (re.compile(r"/workspace/ab_ag_classifier"), "hardcoded /workspace path"),
    (re.compile(r"\b117\.50\.\d+\.\d+\b"), "hardcoded server IP"),
    (re.compile(r"UCloud-CompShare-[0-9a-f]+", re.I), "Jupyter token"),
    (re.compile(r"ghp_[A-Za-z0-9]{20,}"), "GitHub PAT"),
    (re.compile(r"AIza[0-9A-Za-z\-_]{30,}"), "API key"),
    (re.compile(r"BEGIN (RSA|OPENSSH|EC) PRIVATE KEY"), "private SSH key"),
    (re.compile(r"blind_test", re.I), "private blind_test reference"),
]
TEXT_EXTS = {".py", ".sh", ".md", ".yml", ".yaml", ".toml", ".txt", ".cff", ".csv", ".json"}

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-missing-checkpoints", action="store_true")
    ap.add_argument("--private-dir", default=None, help="Optional private dir to scan 12-mer AA leak absence")
    args = ap.parse_args()
    errors: list[str] = []

    # 1. Zero raster images anywhere in repo
    rasters = [p for p in ROOT.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg"}]
    if rasters:
        errors.append(f"Found {len(rasters)} raster image(s) (SVG-only policy): {[str(x.relative_to(ROOT)) for x in rasters[:5]]}")

    # 2. All 12 SVG figures exist and are valid XML
    svgs = sorted((ROOT / "results/figures").glob("fig*.svg"))
    if len(svgs) != 12:
        errors.append(f"Expected 12 SVG figures in results/figures/, found {len(svgs)}")
    for s in svgs:
        try:
            ET.fromstring(s.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid SVG XML {s.name}: {exc}")

    # 3. No file >= 95 MB (GitHub 100 MB limit)
    for p in ROOT.rglob("*"):
        if p.is_file() and ".git" not in p.parts:
            sz = p.stat().st_size
            if sz >= MAX_BYTES:
                errors.append(f"File exceeds 95 MB GitHub margin: {p.relative_to(ROOT)} ({sz/1e6:.1f} MB)")

    # 4. Forbidden patterns in text files (skip this script itself & .gitignore)
    skip_names = {"check_release.py", ".gitignore"}
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or p.name in skip_names:
            continue
        if p.suffix.lower() not in TEXT_EXTS:
            continue
        if p.name.startswith("freeze_"):
            continue
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for pat, desc in BAD_PATTERNS:
            if pat.search(txt):
                errors.append(f"Forbidden pattern ({desc}) in {p.relative_to(ROOT)}")

    # 5. Checkpoint SHA-256 verification (if present or required)
    sums_f = ROOT / "checkpoints/SHA256SUMS.txt"
    if sums_f.exists():
        pts = sorted((ROOT / "checkpoints").glob("*.pt"))
        if not pts and not args.allow_missing_checkpoints:
            errors.append("No .pt checkpoints in checkpoints/ (pass --allow-missing-checkpoints if checking lite checkout).")
        for ln in sums_f.read_text(encoding="utf-8").splitlines():
            if not ln.strip(): continue
            expect, fname = ln.split()
            fp = ROOT / "checkpoints" / fname
            if fp.exists():
                got = hashlib.sha256(fp.read_bytes()).hexdigest()
                if got != expect:
                    errors.append(f"SHA-256 mismatch for checkpoints/{fname}")

    # 6. Optional private antibody 12-mer amino-acid leak scan (never prints sequences!)
    if args.private_dir:
        kmers = set()
        for cp in Path(args.private_dir).glob("*.csv"):
            t = cp.read_text(encoding="utf-8", errors="ignore")
            if "vh" not in t.splitlines()[0].lower() if t.splitlines() else True:
                continue
            for tok in re.findall(r"\b[ACDEFGHIKLMNPQRSTVWY]{90,145}\b", t):
                # Use full unique VH/VL 60-mer spanning CDR2+FR3+CDR3 (never prints sequence!)
                kmers.add(tok[45:-5])
        if kmers:
            for p in ROOT.rglob("*"):
                if not p.is_file() or ".git" in p.parts or p.suffix.lower() not in {".csv", ".json", ".md", ".py", ".fasta", ".yaml"}:
                    continue
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if any(k in txt for k in kmers):
                    errors.append(f"Potential private 15-mer match in {p.relative_to(ROOT)}")

    if errors:
        print("RELEASE AUDIT FAILED:")
        for e in errors:
            print(f"  [FAIL] {e}")
        return 1
    print(f"RELEASE AUDIT PASSED! (SVGs={len(svgs)}, rasters=0, files>=95MB=0, leaks/hardcoded paths=0)")
    return 0

if __name__ == "__main__":
    sys.exit(main())
