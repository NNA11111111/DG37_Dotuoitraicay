# Checks the package: (1) every file against SHA256SUMS.txt before anything is run, (2) after the analysis scripts were run, whether the numbers are the same.
# Usage: python -B kiem_goi.py truoc   (before)      python -B kiem_goi.py sau   (after)
import hashlib, json, sys
from pathlib import Path

G = Path(__file__).resolve().parent; luu = dict(reversed(x.split("  ", 1)) for x in (G / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()); KQ = ("3_ket_qua/goi_cd/ket_qua_goi_cd.json", "3_ket_qua/goi_F/ket_qua_goi_F.json", "3_ket_qua/goi_G/ket_qua_goi_G.json", "3_ket_qua/goi_G/kiem_goi_G.json", "3_ket_qua/so_lieu_kiem_gop_y_v9.json", "3_ket_qua/goi_H/ket_qua_goi_H.json", "3_ket_qua/goi_H/kiem_goi_H.json", "3_ket_qua/goi_H/tham_do_goi_H.json", "3_ket_qua/so_lieu_kiem_gop_y_v12.json", "3_ket_qua/so_lieu_kiem_gop_y_v13.json", "3_ket_qua/so_lieu_kiem_gop_y_v14.json", "3_ket_qua/xem_nhan/ket_qua_xem_nhan.json", "3_ket_qua/so_lieu_kiem_gop_y_v15.json", "3_ket_qua/goi_V/ket_qua_goi_V.json", "3_ket_qua/so_lieu_kiem_gop_y_v16.json", "3_ket_qua/so_lieu_kiem_gop_y_v17.json", "3_ket_qua/so_lieu_kiem_gop_y_v18.json")


def so(a, b, p=""):
    if isinstance(a, dict):
        return max([0.0, *(so(a[k], b[k], p + "/" + k) for k in a)]) if a.keys() == b.keys() else float("inf")
    if isinstance(a, list):
        return max([0.0, *(so(x, y, p) for x, y in zip(a, b))]) if len(a) == len(b) else float("inf")
    if isinstance(a, (int, float)) and not isinstance(a, bool) and isinstance(b, (int, float)):
        return 0.0 if a != a and b != b else abs(a - b)
    return 0.0 if a == b else float("inf")


if sys.argv[1:] == ["sau"]:
    for t in KQ:
        print(t, "largest difference:", so(json.loads((G / (t + ".luu")).read_text(encoding="utf-8")), json.loads((G / t).read_text(encoding="utf-8"))))
else:
    sai = [t for t, h in luu.items() if hashlib.sha256((G / t).read_bytes()).hexdigest() != h]; print(len(luu), "files,", "all as listed" if not sai else f"changed: {sai}")
    if not sai:
        [(G / (t + ".luu")).write_bytes((G / t).read_bytes()) for t in KQ]
