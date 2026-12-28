# DG37, goi G - KIEM DOC LAP, viet sau khi co ket qua: tinh lai cac so trung binh bang sklearn, khong dung ma cua phan_tich_goi_G.py. Khong co khoang tin cay.
# Chay: python -B kiem_goi_G.py  ->  3_ket_qua/goi_G/kiem_goi_G.json      (duoi mot phut)
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; R = O / "3_ket_qua"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_goi_cd as cd

nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); n = len(nd); y2 = (nd.nhan == "Rotten").astype(int).values; y24 = cd.nhan_lop(nd, 24); G = R / "goi_G"; ra = {"ghi_chu": "Kiểm độc lập bằng sklearn, chỉ có số trung bình."}; tb = lambda v: round(float(np.mean(v)), 4)
# ---- a. thi nghiem 1
Z = np.load(R / "notebook_3" / "chia.npz"); q = pd.read_csv(R / "notebook_3" / "cham.csv", keep_default_na=False); q = q[q.nhom == "abc"]; cum = nd.cum.values; CH = [("DINOv2", "frozen"), ("DINOv2", "finetune"), ("ResNet18", "frozen"), ("ResNet18", "finetune"), ("ResNet18", "toan_mang")]; B = {}
for k in range(10):
    te = Z[f"test__{k:02d}"].astype(int); tr = np.setdiff1d(np.arange(n), te); ngoai = ~np.isin(cum[te], cum[tr]); ro, sa = (np.isin(cum[te], cum[Z[f"abc__{k:02d}__{b}"].astype(int)]) for b in ("ro", "sach")); mot = ~pd.Series(cum[te]).duplicated().values; g = q[q.cap == k]; vt = g.vt.values.astype(int); w = g.trong_so.values.astype(float); lq = (g.muc != "khong").values; vi = {u: i for i, u in enumerate(te)}; j = [vi[u] for u in vt]; Y = y2[te]
    for c in CH:
        x = np.load(G / f"G1__{k:02d}__{c[0]}__{c[1]}__thuong" / "du_doan.npz")["doan"].astype(int); a, b = ((np.load(R / "notebook_4" / f"abc__{k:02d}__{s}__{c[0]}__{c[1]}" / "du_doan.npy") > .5).astype(int) for s in ("ro", "sach")); gh = np.where(sa & ~ro, b[te], a[te]); f = lambda t, p, s=None: 100 * f1_score(t, p, sample_weight=s, average="macro")
        r = {"anh": f(Y, x), "cum": f(Y[mot], x[mot]), "cham": f(y2[vt], x[j], w), "khong_ho_hang": f(Y[ngoai], x[ngoai]), "ghep": f(Y, gh), "sach": f(y2[vt], b[vt], w), "ro": f(y2[vt], a[vt], w), "lq": f(y2[vt][lq], x[j][lq]), "lq_sach": f(y2[vt][lq], b[vt][lq]), "lq_ro": f(y2[vt][lq], a[vt][lq]), "dc": f(y2[vt][~lq], x[j][~lq]), "dc_sach": f(y2[vt][~lq], b[vt][~lq]), "dc_ro": f(y2[vt][~lq], a[vt][~lq]), "co_ho_hang": 100 * (1 - ngoai.mean())}
        for t, v in r.items():
            B.setdefault((c, t), []).append(v)
A = {t: {"TB4": tb([B[c, t] for c in CH[:4]]), "ResNet18 toan_mang": tb(B[CH[4], t])} for t in r}; h = lambda a, b: {m: round(A[a][m] - A[b][m], 4) for m in A[a]}
ra["a"] = {"diem": A, "do_thang_tru_ghep": h("anh", "ghep"), "G": h("anh", "sach"), "R": h("anh", "cum"), "M": h("cum", "cham"), "Delta_thuong": h("cham", "sach"), "Delta_cu": h("ro", "sach"), "Delta_thuong_doi_chung": h("dc", "dc_sach"), "Delta_thuong_lien_quan": h("lq", "lq_sach"), "Delta_cu_lien_quan": h("lq_ro", "lq_sach"), "xoa_khoi_test": h("anh", "khong_ho_hang")}
# ---- b, c, d. thi nghiem 3
Z = np.load(O / "1_du_lieu" / "goi_cd" / "chia_cd.npz"); c = pd.read_csv(O / "1_du_lieu" / "goi_cd" / "cham_cd.csv"); lop = sorted(set.intersection(*[set(y24[c.vt[c.cap == k]]) for k in range(10)])); cum3 = Z["cum"]


def cham(lay):
    """lay(k, train) = du doan tren phan test. Tra ve (10, 2): Macro-F1 khi co / khong co anh lien quan."""
    o, loi = [], []
    for k in range(10):
        te = Z[f"{k:02d}__test"].astype(int); vi = {u: i for i, u in enumerate(te)}; g = c[c.cap == k]; j = [vi[u] for u in g.vt]; m = g.muc.values; w = g.trong_so.values.astype(float); d = m == "khong"; Y = y24[g.vt.values]; a, b = lay(k, 1)[j], lay(k, 2)[j]; co, kh = np.where(m == "T", a, b), np.where(m == "T", b, a); f = lambda p: 100 * f1_score(np.r_[Y[~d], Y[d], Y[d]], np.r_[p[~d], a[d], b[d]], sample_weight=np.r_[w[~d], np.full(2 * d.sum(), .5)], labels=lop, average="macro", zero_division=0); o.append((f(co), f(kh))); loi.append(((co != Y)[~d].mean(), (kh != Y)[~d].mean()))
    return np.array(o), np.array(loi)


moi = lambda p, ch, e="doan": (lambda k, b: np.load(G / f"{p}__{k:02d}__{ch}__train{b}" / "du_doan.npz")[e].astype(int)); cu = lambda ch: (lambda k, b: np.load(R / "goi_cd" / f"cap{k:02d}__{ch}__train{b}" / "du_doan.npz")["doan"].astype(int)); X, L = {}, {}
for t, v in {"MobileNetV2": moi("G3", "mbv2_24_tc"), "ResNet18 hat moi": moi("G4", "r18_24_tc"), "ResNet18": cu("r18_24_tc"), "ConvNeXt-Tiny": cu("cnx_24_tc"), **{f"{t} ep{e}": moi(p, ch, f"doan_ep{e:02d}") for t, p, ch in (("MobileNetV2", "G3", "mbv2_24_tc"), ("ResNet18 hat moi", "G4", "r18_24_tc")) for e in (1, 2, 3, 5, 8, 11)}}.items():
    X[t], L[t] = cham(v)
ra["so_lop"] = len(lop); ra["bcd"] = {t: {"co": tb(v[:, 0]), "khong": tb(v[:, 1]), "muc_tang": tb(v[:, 0] - v[:, 1]), "loi_mat_di": round(float(100 * (1 - L[t][:, 0].mean() / L[t][:, 1].mean())), 2), "so_cap_duong": int((v[:, 0] > v[:, 1]).sum())} for t, v in X.items()}
d1, d2 = X["ResNet18"][:, 0] - X["ResNet18"][:, 1], X["ResNet18 hat moi"][:, 0] - X["ResNet18 hat moi"][:, 1]; ra["hat_giong"] = {"hieu": tb(d2 - d1), "lech_chuan_do_hat": round(float((d2 - d1).std(ddof=1) / 2 ** .5), 4), "trung_binh_hai_hat": tb((d1 + d2) / 2)}
ra["thu_hang"] = {f"{a} - {b}": {z: [tb(X[a][:, i] - X[b][:, i]), int((X[a][:, i] > X[b][:, i]).sum())] for i, z in enumerate(("co", "khong"))} for a, b in (("ConvNeXt-Tiny", "ResNet18"), ("ConvNeXt-Tiny", "MobileNetV2"), ("ResNet18", "MobileNetV2"), ("ResNet18 hat moi", "MobileNetV2"))}
o = []
for k in range(10):
    te = Z[f"{k:02d}__test"].astype(int); tr = np.setdiff1d(np.arange(n), te); x = np.load(G / f"G2__{k:02d}__r18_24_tc__thuong" / "du_doan.npz")["doan"].astype(int); ng = ~np.isin(cum3[te], cum3[tr]); f = lambda m: 100 * f1_score(y24[te][m], x[m], labels=lop, average="macro", zero_division=0); o.append((f(np.ones(len(te), bool)), f(ng), 100 * ng.mean()))
o = np.array(o); ra["d"] = {"anh": tb(o[:, 0]), "tru_diem_khong_co": tb(o[:, 0] - X["ResNet18"][:, 1]), "xoa_khoi_test": tb(o[:, 0] - o[:, 1]), "phan_tram_test_con_lai": tb(o[:, 2])}
(G / "kiem_goi_G.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(ra, ensure_ascii=False, indent=None))
