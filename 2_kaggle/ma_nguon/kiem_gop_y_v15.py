# DG37 - cac so mentor yeu cau them trong nhan xet v15 (29/12/2026). THAM DO, viet sau khi thay moi ket qua huan luyen. Khong huan luyen, khong can anh.
# Chay: python -B kiem_gop_y_v15.py  ->  3_ket_qua/so_lieu_kiem_gop_y_v15.json      (khoang mot phut, chay song song)
# nhan: bo hoac sua cac anh ma hai nguoi xem cung thay nhan goc sai. loai_qua: bo tung loai qua khoi thi nghiem 2 (bo anh cua loai do va tinh Macro-F1 tren cac lop con lai). nguong_092: chi giu anh lien quan co ho hang theo ten hoac diem may do tu 0,92.
import collections, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
sys.dont_write_bytecode = True; sys.path.insert(0, str(Path(__file__).resolve().parent))
from chon_xem_nhan import L, R, nap
LAN, HAT = int(os.environ.get("DG37_LAN", 10000)), 20261229


def tung_cap(D, lop, cum, hat=HAT, lan=LAN):
    """Muc tang trung binh hai mang 24 lop. Khoang 95%: rut lai cum (chung cho moi cap chia) va cap chia. Tra ve uoc luong, khoang rut lai, khoang t hieu chinh Nadeau-Bengio, so cap chia duong."""
    _, ma = np.unique(cum[D.vt.to_numpy()], return_inverse=True); C = ma.max() + 1; rng = np.random.default_rng(hat); G = np.zeros((lan + 1, 10), np.float32); K = []
    for k in range(10):
        s = (D.cap == k).to_numpy(); d = D[s]; r = (d.muc != "khong").to_numpy(); w, y = d.w.to_numpy(), d.y.to_numpy(); n = len(d); A = {}
        for m in ("r18", "cnx"):
            for z in ("co", "kh"):
                tp, mau = np.zeros((n, 24), np.float32), np.zeros((n, 24), np.float32); i = np.arange(n)
                for p, h in ((d[f"{m}_{z}"].to_numpy(), w * r), (d[m + "_1"].to_numpy(), .5 * w * ~r), (d[m + "_2"].to_numpy(), .5 * w * ~r)):
                    np.add.at(tp, (i, y), h * (p == y)); np.add.at(mau, (i, y), h); np.add.at(mau, (i, p), h)
                A[m, z] = tp[:, lop], mau[:, lop]
        K.append((ma[s], A))
    for a in range(0, lan + 1, 500):
        b = min(lan + 1, a + 500); W = np.bincount((rng.integers(0, C, (b - a, C)) + np.arange(b - a)[:, None] * C).ravel(), minlength=(b - a) * C).reshape(b - a, C).astype(np.float32); W[0] = 1 if a == 0 else W[0]
        for k, (j, A) in enumerate(K):
            Wk = W[:, j]; f = lambda q: (200 * np.divide(Wk @ q[0], Wk @ q[1], out=np.zeros((b - a, len(lop)), np.float32), where=(Wk @ q[1]) > 0)).mean(1); G[a:b, k] = np.mean([f(A[m, "co"]) - f(A[m, "kh"]) for m in ("r18", "cnx")], 0)
    i = rng.integers(0, 10, (lan, 10)); q = np.percentile(np.take_along_axis(G[1:], i, 1).mean(1), [2.5, 97.5]); g = G[0].astype(float)
    from scipy import stats
    Z = np.load(L / "goi_cd" / "chia_cd.npz"); ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in range(10)])); h = stats.t.ppf(.975, 9) * (g.var(ddof=1) * (.1 + ti)) ** .5; r3 = lambda v: round(float(v), 3)
    return {"uoc": [r3(g.mean()), r3(q[0]), r3(q[1])], "t": [r3(g.mean()), r3(g.mean() - h), r3(g.mean() + h)], "so_cap_duong": int((g > 0).sum())}


def viec(ten):
    nd, cum, loai, y, D, M = nap(); lop = np.array(sorted(set.intersection(*[set(g.y) for _, g in D.groupby("cap")]))); lq = (D.muc != "khong").to_numpy(); sai = lq & np.all([D[m + "_kh"] != D.y for m in M], 0)
    if ten == "goc": return tung_cap(D, lop, cum)
    if ten == "bo_94": return tung_cap(D[~sai], lop, cum)
    if ten.startswith("nhan_"):
        K = pd.read_csv(L / "xem_nhan_khoa.csv").set_index("ma"); a, b = (pd.read_csv(R / "xem_nhan" / f"xem_nhan_{n}.csv").set_index("ma").loc[K.index] for n in ("nguoi_1", "nguoi_2")); moi = {}
        for m, g in K.iterrows():
            q = [(a[c][m] if a[c][m] == b[c][m] and a[c][m] != "KhongChac" else g[e]) for c, e in (("loai", "loai"), ("trang_thai", "nhan"))]
            if q != [g.loai, g.nhan]: moi[g.vt] = 2 * loai.index(q[0]) + (q[1] == "Rotten")
        assert len(moi) == 20
        if ten == "nhan_bo": return tung_cap(D[~D.vt.isin(list(moi))], lop, cum)
        E = D.copy(); E["y"] = [moi.get(v, c) for v, c in zip(D.vt, D.y)]; return tung_cap(E, lop, cum)
    if ten.startswith("bo_"):
        c = loai.index(ten[3:]); c = [2 * c, 2 * c + 1]; return tung_cap(D[~D.y.isin(c)], np.setdiff1d(lop, c), cum)
    if ten == "nguong_092":
        Z = np.load(L / "goi_cd" / "chia_cd.npz"); t = Z["ten"]; P = pd.read_csv(R / "goi_E" / "cap_da_so.csv.gz"); n = len(nd); l = nd.loai.to_numpy(); P = P[(P.a < n) & (P.b < n) & (P.diem >= .92)]; P = P[l[P.a] == l[P.b]]; ke = collections.defaultdict(set)
        for u, v in zip(t[P.a], t[P.b]): ke[u].add(v); ke[v].add(u)
        co = np.zeros(len(D), bool)
        for k in range(10):
            tr = {z: set(t[Z[f"{k:02d}__{z}"]].tolist()) for z in "12"}
            for i in np.flatnonzero(lq & (D.cap == k).to_numpy()): s = tr["2" if D.muc[i] == "X" else "1"]; co[i] = t[D.vt[i]] in s or bool(ke[t[D.vt[i]]] & s)
        E = D[~lq | co].copy(); r = E.muc != "khong"; f = D[lq].groupby(["cap", "y"]).w.sum() / E[r].groupby(["cap", "y"]).w.sum(); E.loc[r, "w"] = E.w[r] * [f[z] for z in zip(E.cap[r], E.y[r])]
        return {"so_anh": [int(co.sum()), int(lq.sum())], **tung_cap(E, lop, cum)}
    if ten == "dem":
        S = D[sai]; cung = np.all([S[m + "_kh"] == S.r18_kh for m in M], 0); gop = {m: [] for m in ("r18", "cnx")}
        co4 = int(np.all([S[m + "_co"] == S.y for m in M], 0).sum()); return {"luot": len(S), "anh": int(S.vt.nunique()), "bon_mang_cung_mot_nhan": int(cung.sum()), "cung_qua_nguoc_tuoi_hong": int((cung & (S.r18_kh // 2 == S.y // 2)).sum()), "co_ho_hang_thi_ca_bon_dung_nhan_goc": co4}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); Q = ["Apple", "Banana", "BellPepper", "Carrot", "Cucumber", "Mango", "Okra", "Orange", "Potato", "Strawberry", "Tomato"]; V = ["dem", "goc", "bo_94", "nhan_bo", "nhan_sua", "nguong_092"] + ["bo_" + q for q in Q]
    with ProcessPoolExecutor(6) as ex: ra = {"ghi_chu": "Thăm dò, viết sau khi thấy mọi kết quả. Mức tăng Macro-F1 của hai mạng 24 lớp ở thí nghiệm 2: [ước lượng, cận dưới, cận trên 95%], điểm phần trăm.", **dict(zip(V, ex.map(viec, V)))}
    if LAN == 10000: (R / "so_lieu_kiem_gop_y_v15.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in ra.items(): print(k, v)
