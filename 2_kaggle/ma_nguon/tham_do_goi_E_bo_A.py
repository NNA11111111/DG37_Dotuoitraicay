# DG37, goi E - THAM DO, viet SAU khi thay ket qua goi E. (1) Cac cap bo A chup cach tren 10 phut ma diem cao co phai la mot anh bi chup man hinh hai lan khong: xem nhip chup.
# (2) Neu dung thi tap train cua thi nghiem 2 (chia theo gio chup) con anh trung khong, va hai hieu cua thi nghiem 2 doi the nao khi bo cac anh do.
# (3) Dem so anh da kiem cua thi nghiem 1 o tung nguong (dung dinh nghia "da_kiem" cua phan_tich_goi_E.py).
# Chay: python -B tham_do_goi_E_bo_A.py      (duoi mot phut). Ghi 3_ket_qua/goi_E/tham_do_bo_A.json
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import dg37_do_trung as dt
import dg37_goi1_phan_tich as pt

O = MA.parents[1]; R = O / "3_ket_qua"; nd, y, noi, P, D = pt.doc_ket_qua(R / "notebook_3", R / "notebook_4"); q, yy, X = D["A"]; Z = np.load(R / "notebook_3" / "chia.npz"); n = len(nd)
x = pd.read_csv(R / "goi_E" / "cap_da_so.csv.gz", usecols=["a", "b", "co", "diem", "phan_chung"]); L = dt.loai_cap(x, nd); t = dt.gio_chup(nd); nh = (nd.loai + "/" + nd.nhan).values; _, nhom = np.unique(nd.cum_ten.values, return_inverse=True); ra = {"ghi_chu": "THAM DO, viet sau khi thay ket qua goi E."}

# (1) nhip chup lai: cap diem cao co cap khac (anh khac) lech gio nhu nhau trong 10 giay va chup trong vong 2 phut o ca hai lan
v = x[L["xa_gio"] & (x.phan_chung >= dt.PHU)]; g = pd.DataFrame({"nh": nh[v.a.values], "lo": np.minimum(t[v.a.values], t[v.b.values]), "hi": np.maximum(t[v.a.values], t[v.b.values]), "d": v.diem.values}).groupby(["nh", "lo", "hi"]).d.max().reset_index()


def nhip(v, s=10):
    k = 0
    for _, w in v.groupby("nh"):
        lo, hi = w.lo.values, w.hi.values; gan = np.abs(lo[:, None] - lo[None]); k += int(((np.abs((hi - lo)[:, None] - (hi - lo)[None]) <= s) & (gan <= 120) & (gan > 0) & (np.abs(hi[:, None] - hi[None]) > 0)).any(1).sum())
    return k


cao, thap, rng = g[g.d >= .8], g[g.d < .3], np.random.default_rng(20261225); so = cao.nh.value_counts(); nul = [nhip(pd.concat([thap[thap.nh == h].sample(c, random_state=int(rng.integers(1 << 30))) for h, c in so.items()])) for _ in range(1000)]
ra["nhip_chup_lai"] = {"cap_anh_goc_xa_gio": len(g), "diem_tu_0.8": len(cao), "diem_0.55_den_0.8": int(((g.d >= .55) & (g.d < .8)).sum()), "duoi_0.5": int((g.d < .5).sum()), "cung_nhip": nhip(cao), "ngau_nhien_trung_binh": round(float(np.mean(nul)), 1), "ngau_nhien_lon_nhat": int(max(nul)), "so_lan": 1000}

# (2) thi nghiem 2
that = x.b.values < n; cap = sorted(X); ra["thi_nghiem_2"] = {}; ra["so_anh_da_kiem"] = {}; q1 = D["abc"][0]
for ng in (.5, .7, .8, .88, .92):
    ok = dt.la_cung_anh(x, ng) & that; ke = defaultdict(set)
    for u, w in zip(nhom[x.a.values[ok]], nhom[x.b.values[ok]]):
        if u != w:
            ke[u].add(w); ke[w].add(u)
    dk = [0, 0, 0, 0]                      # lien quan da kiem, tong lien quan, doi chung da kiem, tong doi chung (cong 10 lan chia)
    for k in sorted(set(q1.cap)):
        T1, T2 = (set(nhom[Z[f"abc__{k:02d}__{b}"]]) for b in ("ro", "sach")); h = q1[q1.cap == k]
        for u, m in zip(nhom[h.vt.values], h.muc.values):
            r_, s_ = (u in T or not ke[u].isdisjoint(T) for T in (T1, T2)); i = 2 * (m == "khong"); dk[i] += int((not s_) and (r_ if m != "khong" else not r_)); dk[i + 1] += 1
    ra["so_anh_da_kiem"][str(ng)] = dk; co = {}
    for b in ("khac_anh", "xa_gio"):
        c = np.zeros(len(q), bool)
        for k in cap:
            T = set(nhom[Z[f"A__{k:02d}__{b}"]]); s = (q.cap == k).values; assert not any(u in T for u in nhom[q.vt.values[s]]); c[s] = [not ke[u].isdisjoint(T) for u in nhom[q.vt.values[s]]]
        co[b] = c
    r = {"anh_chup": len(q), "co_ban_chup_lai_trong_train": {b: [int(c.sum()), round(100 * float(c.mean()), 1)] for b, c in co.items()}}
    for ten, giu in (("bo_neu_co_o_xa_gio", ~co["xa_gio"]), ("bo_neu_co_o_khac_anh_hoac_xa_gio", ~(co["khac_anh"] | co["xa_gio"]))):
        X2 = {k: {b: z[giu[(q.cap == k).values]] for b, z in X[k].items()} for k in cap}; a = pt.phan_tich_A(q[giu].reset_index(drop=True), yy[giu], X2); r[ten] = {"con_lai": int(giu.sum()), **{k: a[k] for k in a if "tru" in k}}
    ra["thi_nghiem_2"][str(ng)] = r
(R / "goi_E" / "tham_do_bo_A.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(ra["nhip_chup_lai"], ra["so_anh_da_kiem"])
for k, r in ra["thi_nghiem_2"].items():
    print(k, r["co_ban_chup_lai_trong_train"])
    for t_ in ("bo_neu_co_o_xa_gio", "bo_neu_co_o_khac_anh_hoac_xa_gio"):
        print("   ", t_, r[t_]["con_lai"], {a: {b: c for b, c in w.items() if b.startswith(("TB", "ResNet18 toan"))} for a, w in r[t_].items() if isinstance(w, dict)})
