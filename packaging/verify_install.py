"""Verify every file of the portable build's _internal folder against the pip RECORD hashes.
Usage: python verify_sherpa.py <portable folder>   (or no argument inside the folder)"""
import sys, os, csv, glob, hashlib, base64

root = os.path.join(sys.argv[1] if len(sys.argv) > 1 else ".", "_internal")
bad = chk = 0
for rec in glob.glob(os.path.join(root, "*.dist-info", "RECORD")):
    with open(rec, encoding="utf-8", errors="replace", newline="") as f:
        rows = list(csv.reader(f))
    for row in rows:
        if len(row) < 3 or not row[1] or row[0].startswith(".."):
            continue
        p = os.path.join(root, row[0])
        if not os.path.exists(p):
            continue
        chk += 1
        with open(p, "rb") as fh:
            h = base64.urlsafe_b64encode(hashlib.sha256(fh.read()).digest()).rstrip(b"=").decode()
        if h != row[1].split("=", 1)[1]:
            bad += 1
            print("BAD ", p, os.path.getsize(p), "bytes, expected", row[2])
print(f"checked {chk} files, {bad} bad")
sys.exit(1 if bad else 0)
