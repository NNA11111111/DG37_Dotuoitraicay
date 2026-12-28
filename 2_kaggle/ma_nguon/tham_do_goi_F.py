# DG37, goi F - THAM DO, viet SAU KHI thay ket qua. Khong dung ma cua phan_tich_goi_F.py: tinh lai so chinh bang sklearn, va xem bao nhieu phan muc tang them la do can lai ti trong anh lien quan.
# Chay: python -B tham_do_goi_F.py  ->  3_ket_qua/goi_F/tham_do_goi_F.json
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; R = O / "3_ket_qua"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_goi_cd as cd

D = np.load(R / "goi_F" / "do_giong_sscd.npz"); nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); T = 7500; ra = {"ghi_chu": "Thăm dò, làm sau khi thấy kết quả. Chỉ có số trung bình, không có khoảng tin cậy."}


def lay(cham, a, b, k_):
    """Do giong lon nhat trong hai train, xep theo hang cua cham."""
    x, y = (np.empty(len(cham), int) for _ in range(2))
    for k in range(10):
        i = np.flatnonzero(cham.cap.values == k); p = {u: n for n, u in enumerate(D[f"{k_}_{k}_vt"].astype(int))}; r = [p[u] for u in cham.vt.values[i].astype(int)]; x[i], y[i] = D[f"{k_}_{k}_{a}"][r], D[f"{k_}_{k}_{b}"][r]
    return x, y


def chinh_ti_trong(w, lq, cap, dich):
    """Nhan trong so anh lien quan o tung cap de chung chiem dung phan `dich` (tung cap)."""
    w = w.copy()
    for k in range(10):
        q = (cap == k) & lq; d = (cap == k) & ~lq; w[q] *= dich[k] * w[d].sum() / ((1 - dich[k]) * w[q].sum())
    return w


phan_lq = lambda w, lq, cap: np.array([w[(cap == k) & lq].sum() / w[cap == k].sum() for k in range(10)])
# ---- thi nghiem 1
q = pd.read_csv(R / "notebook_3" / "cham.csv", keep_default_na=False); q = q[q.nhom == "abc"].reset_index(drop=True); y = (nd.nhan == "Rotten").astype(int).values; vt, cap, w = q.vt.values.astype(int), q.cap.values, q.trong_so.values.astype(float); lq = (q.muc != "khong").values; ro, sa = lay(q, "ro", "sach", "tn1")
CH = [("DINOv2", "frozen"), ("DINOv2", "finetune"), ("ResNet18", "frozen"), ("ResNet18", "finetune")]; P = {(k, b, c): np.load(R / "notebook_4" / f"abc__{k:02d}__{b}__{c[0]}__{c[1]}" / "du_doan.npy") >= .5 for k in range(10) for b in ("ro", "sach") for c in CH}


def t1(g, w):
    f = lambda k, b, c, i: 100 * f1_score(y[vt[i]], P[k, b, c][vt[i]], sample_weight=w[i], average="macro"); return float(np.mean([f(k, "ro", c, i) - f(k, "sach", c, i) for k in range(10) for i in [np.flatnonzero((cap == k) & g)] for c in CH]))


g = np.where(lq, (ro >= T) & (sa < T), (ro < T) & (sa < T)); w2 = np.where(g, w, 0.0); goc = phan_lq(w, lq, cap)
ra["thi_nghiem_1"] = {"tat_ca_anh": round(t1(np.ones(len(q), bool), w), 4), "anh_da_kiem_trong_so_cu": round(t1(g, w), 4), "ti_trong_lien_quan_truoc": round(100 * goc.mean(), 1), "ti_trong_lien_quan_sau_loc": round(100 * phan_lq(w2, lq, cap).mean(), 1), "anh_da_kiem_cung_ti_trong_nhu_truoc": round(t1(g, chinh_ti_trong(w2, lq, cap, goc)), 4), "chi_bo_anh_lien_quan_con_sot": round(t1(~(lq & (sa >= T)), w), 4)}
# ---- thi nghiem 3
c = pd.read_csv(O / "1_du_lieu" / "goi_cd" / "cham_cd.csv"); Z = np.load(O / "1_du_lieu" / "goi_cd" / "chia_cd.npz"); m, cap, vt, w = c.muc.values, c.cap.values, c.vt.values.astype(int), c.trong_so.values.astype(float); lq = m != "khong"; a, b = lay(c, "train1", "train2", "tn3"); da, chua = np.where(m == "X", b, a), np.where(m == "X", a, b); y24 = cd.nhan_lop(nd, 24); MANG = ("r18_24_tc", "cnx_24_tc")
Q = {(k, h, z): np.load(R / "goi_cd" / f"cap{k:02d}__{h}__train{z}" / "du_doan.npz")["doan"].astype(int) for k in range(10) for h in MANG for z in (1, 2)}; cho = {k: {u: n for n, u in enumerate(Z[f"{k:02d}__test"].tolist())} for k in range(10)}


def t3(g, w):
    lop = sorted(set.intersection(*[set(y24[vt[(cap == k) & g]]) for k in range(10)])); o = []
    for k in range(10):
        i = np.flatnonzero((cap == k) & g); j = [cho[k][u] for u in vt[i]]; dc = ~lq[i]; Y, W = y24[vt[i]], w[i]
        for h in MANG:
            p1, p2 = Q[k, h, 1][j], Q[k, h, 2][j]; co, kh = np.where(m[i] == "T", p1, p2), np.where(m[i] == "T", p2, p1); f = lambda p: 100 * f1_score(np.r_[Y[~dc], Y[dc], Y[dc]], np.r_[p[~dc], p1[dc], p2[dc]], sample_weight=np.r_[W[~dc], .5 * W[dc], .5 * W[dc]], labels=lop, average="macro", zero_division=0); o.append(f(co) - f(kh))
    return float(np.mean(o))


g = np.where(lq, (da >= T) & (chua < T), (da < T) & (chua < T)); w2 = np.where(g, w, 0.0); goc = phan_lq(w, lq, cap)
ra["thi_nghiem_3"] = {"tat_ca_anh": round(t3(np.ones(len(c), bool), w), 4), "anh_da_kiem_trong_so_cu": round(t3(g, w), 4), "ti_trong_lien_quan_truoc": round(100 * goc.mean(), 1), "ti_trong_lien_quan_sau_loc": round(100 * phan_lq(w2, lq, cap).mean(), 1), "anh_da_kiem_cung_ti_trong_nhu_truoc": round(t3(g, chinh_ti_trong(w2, lq, cap, goc)), 4), "chi_bo_anh_lien_quan_con_sot": round(t3(~(lq & (chua >= T)), w), 4)}
(R / "goi_F" / "tham_do_goi_F.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(ra, ensure_ascii=False, indent=1))
