# DG37, goi C+D - THAM DO, viet SAU khi thay ket qua (26/12/2026). Khong thay ket qua theo ke hoach trong ket_qua_goi_cd.json.
# (1) tinh lai diem bang sklearn, khong dung ham cua du an; (2) xem muc tang den tu dau: kieu noi, bo anh, loai qua, kieu loi; (3) 24 lop gop ve tuoi/hong so voi mang 2 lop.
# Chay: python -B tham_do_goi_cd.py   (khoang mot phut) -> 3_ket_qua/goi_cd/tham_do_goi_cd.json
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); O = Path(__file__).resolve().parents[2]; R = O / "3_ket_qua" / "goi_cd"; LAN = 2000
nd = pd.read_csv(O / "3_ket_qua/notebook_3/anh.csv", dtype=str); Z = dict(np.load(O / "1_du_lieu/goi_cd/chia_cd.npz")); q = pd.read_csv(O / "1_du_lieu/goi_cd/cham_cd.csv"); cum = Z["cum"]
P = {}
for f in R.glob("cap*/metrics.json"):
    h = json.loads(f.read_text(encoding="utf-8"))["cau_hinh"]; P[h["cap"], h["cau_hinh"], h["train"]] = np.load(f.parent / "du_doan.npz")["doan"].astype(int)
LOAI = ["Apple", "Banana", "BellPepper", "BitterGourd", "Carrot", "Cucumber", "Mango", "Okra", "Orange", "Potato", "Strawberry", "Tomato"]
import dg37_goi_cd as cd
assert list(cd.LOAI12) == LOAI or set(cd.LOAI12) == set(LOAI); L12 = list(cd.LOAI12)
hong = (nd.nhan == "Rotten").astype(int).values; y24 = 2 * nd.loai.map({t: i for i, t in enumerate(L12)}).values.astype(int) + hong
CH = ("r18_2_tho", "r18_2_tc", "r18_24_tc", "cnx_24_tc"); D = []
for k in range(10):
    g = q[q.cap == k].reset_index(drop=True); te = Z[f"{k:02d}__test"]; j = np.searchsorted(te, g.vt.values); assert (te[j] == g.vt.values).all()
    t = pd.DataFrame({"cap": k, "vt": g.vt, "cum": cum[g.vt], "muc": g.muc, "w": g.trong_so, "ten": g.cung_ten, "nghi": g.con_nghi_ma_bam, "bo": nd.bo.values[g.vt], "loai": nd.loai.values[g.vt], "y2": hong[g.vt], "y24": y24[g.vt]})
    for c in CH:
        t[c + "|1"], t[c + "|2"] = P[k, c, 1][j], P[k, c, 2][j]
        t[c + "|co"], t[c + "|kg"] = np.where(t.muc == "X", t[c + "|2"], t[c + "|1"]), np.where(t.muc == "X", t[c + "|1"], t[c + "|2"])
    co1, co2 = pd.Series(cum[Z[f"{k:02d}__1"]]).value_counts(), pd.Series(cum[Z[f"{k:02d}__2"]]).value_counts(); t["co_cum"] = np.where(t.muc == "T", t.cum.map(co1), np.where(t.muc == "X", t.cum.map(co2), 0)); D.append(t)
D = pd.concat(D, ignore_index=True); D.loc[:, "co_cum"] = D.co_cum.fillna(0); LOP = sorted(set.intersection(*[set(g.y24) for _, g in D.groupby("cap")])); ra = {"ghi_chu": "tham do, viet sau khi thay ket qua"}


def diem(g, c, cot, nhan, lop, f=lambda v: v):
    """Macro-F1 bang sklearn: anh lien quan theo cot, doi chung tinh nua moi model."""
    a = g[g.muc != "khong"]; b = g[g.muc == "khong"]; y = np.r_[a[nhan], b[nhan], b[nhan]]; p = f(np.r_[a[f"{c}|{cot}"], b[f"{c}|1"], b[f"{c}|2"]].astype(int)); w = np.r_[a.w, np.full(2 * len(b), .5)]; return 100 * f1_score(y, p, labels=lop, average="macro", sample_weight=w, zero_division=0)


KQ = json.loads((R / "ket_qua_goi_cd.json").read_text(encoding="utf-8")); lech = 0
for c in CH:
    n, l = ("y2", [0, 1]) if "_2_" in c else ("y24", LOP)
    v = [[diem(g, c, s, n, l) for s in ("co", "kg")] for _, g in D.groupby("cap")]; lech = max(lech, np.abs(np.mean(v, 0) - KQ["diem"]["chinh|" + c]).max())
    if n == "y24":
        v = [[diem(g, c, s, "y2", [0, 1], lambda x: x % 2) for s in ("co", "kg")] for _, g in D.groupby("cap")]; lech = max(lech, np.abs(np.mean(v, 0) - KQ["diem"][f"chinh|{c}|do_tuoi"]).max())
ra["lech_lon_nhat_sklearn"] = float(lech); print("lệch lớn nhất so với sklearn:", lech)

lq = D[D.muc != "khong"].copy(); ra["thanh_phan"] = {"anh_lien_quan": len(lq), "cum_khac_nhau": int(lq.cum.nunique()), "cung_ten_%": round(100 * lq.ten.mean(), 1), "cham_khac_nhau": int(D.vt.nunique()), "co_cum_trung_vi": float(lq.co_cum.median()), "co_cum_tb": float(lq.co_cum.mean()), "co_cum_tren_20_%": round(100 * float((lq.co_cum > 20).mean()), 1)}
print(ra["thanh_phan"]); lq["co"] = pd.cut(lq.co_cum, [0, 1, 3, 10, 50, 1e6], labels=["1", "2-3", "4-10", "11-50", ">50"]).astype(str)
def loi(g):
    r = {"n": len(g)}
    for c in CH:
        n = "y2" if "_2_" in c else "y24"; r[c] = f"{100*(g[c+'|co']!=g[n]).mean():.2f} / {100*(g[c+'|kg']!=g[n]).mean():.2f}"
    return pd.Series(r)
for cot in ("ten", "bo", "co", "muc", "loai", "nghi"):
    t = lq.groupby(cot)[lq.columns.tolist()].apply(loi); ra["loi_co_kg_theo_" + cot] = t.to_dict("index"); print("\nLỗi % (đã thấy / chưa thấy) theo", cot); print(t.to_string())
t = lq.groupby(["bo", "ten"])[lq.columns.tolist()].apply(loi); print(t.to_string())
ra["kieu_loi"] = {}
for c in ("r18_24_tc", "cnx_24_tc"):
    for s in ("co", "kg"):
        p = lq[f"{c}|{s}"]; sai_loai, sai_nhan = p // 2 != lq.y24 // 2, p % 2 != lq.y2; ra["kieu_loi"][f"{c}|{s}"] = {"chi_sai_loai": round(100 * float((sai_loai & ~sai_nhan).mean()), 3), "chi_sai_tuoi_hong": round(100 * float((~sai_loai & sai_nhan).mean()), 3), "sai_ca_hai": round(100 * float((sai_loai & sai_nhan).mean()), 3)}
print(json.dumps(ra["kieu_loi"], indent=1))

# rut lai cum va cap chia, viet rieng, khong dung ma phan tich
rng = np.random.default_rng(7); cu, D["ic"] = np.unique(D.cum, return_inverse=True)[0], np.unique(D.cum, return_inverse=True)[1]; W = np.stack([np.bincount(rng.integers(0, len(cu), len(cu)), minlength=len(cu)) for _ in range(LAN)]).astype(np.float32); W = np.r_[np.ones((1, len(cu)), np.float32), W]; Wc = np.r_[np.ones((1, 10)), rng.multinomial(10, [.1] * 10, LAN)]
def f1b(g, p, y, w, C, lop):
    M = np.zeros((len(g), 3 * C), np.float32); i = np.arange(len(g)); M[i, p] += w; M[i, C + y] += w; d = p == y; M[i[d], 2 * C + y[d]] += w[d]; T = W[:, g.ic.values] @ M; a = T[:, :C][:, lop]; b = T[:, C:2 * C][:, lop]; t = T[:, 2 * C:][:, lop]; return 100 * 2 * t / np.maximum(a + b, 1e-9)
def tang(loc, c, gop=False, tung_lop=False):
    """Muc tang Macro-F1 (dai rut lai), chi giu anh lien quan thoa loc; doi chung giu nguyen."""
    r = []
    for k, g in D[loc | (D.muc == "khong")].groupby("cap"):
        dc = (g.muc == "khong").values; a = g[~dc]; b = g[dc]; h = pd.concat([a, b, b]); C, y = (2, h.y2.values) if "_2_" in c or gop else (24, h.y24.values); w = np.r_[a.w, np.full(2 * len(b), .5)].astype(np.float32); u = [0, 1] if C == 2 else LOP; v = []
        for s in ("co", "kg"):
            p = np.r_[a[f"{c}|{s}"], b[f"{c}|1"], b[f"{c}|2"]].astype(int); v.append(f1b(h, p % 2 if gop else p, y, w, C, u))
        r.append(v[0] - v[1])
    r = np.einsum('kbl,bk->bl', np.array(r), Wc) / Wc.sum(1)[:, None]; return r if tung_lop else r.mean(1)
def tom(v):
    return [round(float(v[0]), 3), *[round(float(x), 3) for x in np.percentile(v[1:], [2.5, 97.5])]]
tat = pd.Series(True, D.index); ML = {c: tang(tat, c, tung_lop=True) for c in CH}; M = {c: v.mean(1) for c, v in ML.items()}; G = {c: tang(tat, c, True) for c in ("r18_24_tc", "cnx_24_tc")}
ra["tu_viet_lai"] = {c: tom(v) for c, v in M.items()}; ra["tu_viet_lai"]["TB24"] = tom((M["r18_24_tc"] + M["cnx_24_tc"]) / 2)
ra["cung_thuoc_do_tuoi_hong"] = {"r18 24 lop gop ve 2 lop": tom(G["r18_24_tc"]), "r18 2 lop": tom(M["r18_2_tc"]), "hieu": tom(G["r18_24_tc"] - M["r18_2_tc"])}
ra["bo_tung_loai_qua_TB24"] = {}
for i, t in enumerate(L12):
    l = [j for j, x in enumerate(LOP) if x // 2 != i]
    if len(l) < len(LOP):
        ra["bo_tung_loai_qua_TB24"][t] = tom((ML["r18_24_tc"][:, l].mean(1) + ML["cnx_24_tc"][:, l].mean(1)) / 2)
ra["trong_so_anh_lien_quan_%"] = round(100 * float(np.mean([g.w[g.muc != "khong"].sum() / g.w.sum() for _, g in D.groupby("cap")])), 1); ra["so_anh_cham_moi_cap"] = {m: [int(x) for x in np.array([[(g.muc != "khong").sum() if m == "lien_quan" else (g.muc == "khong").sum()] for _, g in D.groupby("cap")]).ravel()[[0]]] + [int(min((g.muc != "khong").sum() if m == "lien_quan" else (g.muc == "khong").sum() for _, g in D.groupby("cap"))), int(max((g.muc != "khong").sum() if m == "lien_quan" else (g.muc == "khong").sum() for _, g in D.groupby("cap")))] for m in ("lien_quan", "doi_chung")}
ra["bo_cum_to_TB24_co_cum<=10"] = tom((tang(D.co_cum <= 10, "r18_24_tc") + tang(D.co_cum <= 10, "cnx_24_tc")) / 2)
print(json.dumps({k: ra[k] for k in ("tu_viet_lai", "cung_thuoc_do_tuoi_hong", "bo_tung_loai_qua_TB24", "bo_cum_to_TB24_co_cum<=10", "trong_so_anh_lien_quan_%", "so_anh_cham_moi_cap")}, ensure_ascii=False, indent=1))
(R / "tham_do_goi_cd.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
