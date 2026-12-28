# DG37, goi H - KIEM DOC LAP, viet sau khi co ket qua: tinh lai cac so trung binh bang sklearn, khong dung ma cua phan_tich_goi_H.py. Khong co khoang tin cay.
# Chay: python -B kiem_goi_H.py  ->  3_ket_qua/goi_H/kiem_goi_H.json
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; G = O / "3_ket_qua" / "goi_H"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_goi_cd as cd

nd = pd.read_csv(O / "3_ket_qua" / "notebook_3" / "anh.csv", dtype=str); y24 = cd.nhan_lop(nd, 24); H = np.load(O / "1_du_lieu" / "goi_h" / "chia_h.npz"); C = pd.read_csv(O / "1_du_lieu" / "goi_h" / "cham_h.csv"); ra = {"ghi_chu": "Kiểm độc lập bằng sklearn, chỉ có số trung bình."}; tb = lambda v: round(float(np.mean(v)), 4); MANG = ("ResNet18", "MobileNetV2")
doan = lambda b, r, m, t: np.load(G / f"H1__{b}{r:02d}__{m}__{'goc' if t == 'goc' else 'train' + t}" / "du_doan.npz")["doan"].astype(int)
for b in "BA":
    tr, tep = H[f"{b}__goc_train_tep"], H[f"{b}__goc_test_tep"]; lop = np.unique(y24[tr]); te = np.unique(tep); lap = np.bincount(tep, minlength=len(nd))[te]; trung = np.isin(te, tr); Y = np.searchsorted(lop, y24[te]); R = {}
    for r in range(5):
        q = C[(C.bo == b) & (C.lan == r)]; j = np.searchsorted(te, q.vt.values); T = q.muc.values == "T"; w = q.trong_so.values; y = Y[j]; L = np.unique(y)
        for m in MANG:
            a, c, g = (doan(b, r, m, t) for t in ("1", "2", "goc")); co, kh = np.where(T, a[j], c[j]), np.where(T, c[j], a[j]); f = lambda t, p, s: 100 * f1_score(t, p, sample_weight=s, labels=np.unique(t), average="macro", zero_division=0); acc = lambda t, p, s: 100 * np.average(t == p, weights=s); hong = lop % 2
            x = {"f1_co": f(y, co, w), "f1_khong": f(y, kh, w), "dcx_co": acc(y, co, w), "dcx_khong": acc(y, kh, w), "f1_tep_thuong": f(Y, g, lap), "dcx_tep_thuong": acc(Y, g, lap), "f1_cham_thuong": f(y, g[j], w), "2lop_co": f(hong[y], hong[co], w), "2lop_khong": f(hong[y], hong[kh], w), "loi_co": w[co != y].sum(), "loi_khong": w[kh != y].sum()}
            if trung.any():
                x["dcx_sau_khi_xoa"] = acc(Y[~trung], g[~trung], lap[~trung])
            for k in ("byte", "ten"):
                s = q.kieu.values == k
                if s.any():
                    x[f"dcx_co|{k}"], x[f"dcx_khong|{k}"] = acc(y[s], co[s], None), acc(y[s], kh[s], None)
            for t, v in x.items():
                R.setdefault(t, {n: [] for n in MANG})[m].append(v)
    D = {t: {**{m: tb(v[m]) for m in MANG}, "TB2": tb([v[m] for m in MANG])} for t, v in R.items()}; h = lambda a, c: {m: round(D[a][m] - D[c][m], 4) for m in D[a]}; o = {"so_lop_cham": len(L), "diem": D, "DELTA_f1": h("f1_co", "f1_khong"), "DELTA_dcx": h("dcx_co", "dcx_khong"), "DELTA_2lop": h("2lop_co", "2lop_khong"), "tong_do_lech_f1": h("f1_tep_thuong", "f1_khong"), "so_lan_duong": {m: int(sum(np.array(R["f1_co"][m]) > np.array(R["f1_khong"][m]))) for m in MANG}, "loi_mat_di": {m: round(100 * (1 - sum(R["loi_co"][m]) / sum(R["loi_khong"][m])), 2) for m in MANG}}
    o["DELTA_dcx_theo_kieu"] = {k: h(f"dcx_co|{k}", f"dcx_khong|{k}") for k in ("byte", "ten") if f"dcx_co|{k}" in D}
    if trung.any():
        o["giam_khi_xoa"] = h("dcx_tep_thuong", "dcx_sau_khi_xoa"); o["giam_tru_DELTA"] = {m: round(o["giam_khi_xoa"][m] - o["DELTA_dcx"][m], 4) for m in D["dcx_co"]}; o["con_lai_sau_xoa"] = int(lap[~trung].sum())
    ra[f"H1_{b}"] = o
Z = np.load(O / "1_du_lieu" / "goi_cd" / "chia_cd.npz"); c3 = pd.read_csv(O / "1_du_lieu" / "goi_cd" / "cham_cd.csv"); L = sorted(set.intersection(*[set(y24[c3.vt[c3.cap == k]]) for k in range(10)])); K = {t: [] for t in ("tot_nhat", "cuoi", "cu15")}; E = {t: [] for t in K}
for k in range(10):
    g = c3[c3.cap == k].sort_values("vt"); vt = g.vt.values; m = g.muc.values; w = g.trong_so.values.astype(float); d = m == "khong"; Y = y24[vt]; X = [np.load(G / f"H2__TN3{k:02d}__ResNet18__train{t}" / "du_doan.npz") for t in (1, 2)]; te = Z[f"{k:02d}__test"]; vi = {u: i for i, u in enumerate(te)}; cu = [np.load(O / "3_ket_qua" / "goi_cd" / f"cap{k:02d}__r18_24_tc__train{t}" / "du_doan.npz")["doan"][[vi[u] for u in vt]] for t in (1, 2)]
    for t, (a, b) in {"tot_nhat": [x["doan_epoch"][int(np.argmax(x["val"]))] for x in X], "cuoi": [x["doan_epoch"][-1] for x in X], "cu15": cu}.items():
        co, kh = np.where(m == "T", a, b), np.where(m == "T", b, a); f = lambda p: 100 * f1_score(np.r_[Y[~d], Y[d], Y[d]], np.r_[p[~d], a[d], b[d]], sample_weight=np.r_[w[~d], np.full(2 * d.sum(), .5)], labels=L, average="macro", zero_division=0); K[t].append((f(co), f(kh))); E[t].append(((co != Y)[~d].sum(), (kh != Y)[~d].sum()))
ra["H2"] = {t: {"co": tb(np.array(v)[:, 0]), "khong": tb(np.array(v)[:, 1]), "muc_tang": tb(np.array(v)[:, 0] - np.array(v)[:, 1]), "so_cap_duong": int((np.array(v)[:, 0] > np.array(v)[:, 1]).sum()), "loi_mat_di": round(float(100 * (1 - np.array(E[t])[:, 0].sum() / np.array(E[t])[:, 1].sum())), 2)} for t, v in K.items()}
(G / "kiem_goi_H.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(ra, ensure_ascii=False))
