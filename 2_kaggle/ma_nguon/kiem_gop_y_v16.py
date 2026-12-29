# DG37 - tinh lai de kiem ba ban gop y cho v16 (29/12/2026). THAM DO, viet sau khi thay moi ket qua. Khong huan luyen, khong can anh.
# Chay: python -B kiem_gop_y_v16.py  ->  3_ket_qua/so_lieu_kiem_gop_y_v16.json      (khoang mot phut, bon phan chay song song)
# xoa: vi sao xoa anh co ho hang lam diem giam nhieu hon muc tang (lop nao con it anh, bo dau bap thi sao). nguon: anh doi chung va anh lien quan den tu bo nao, trong cung mot bo thi anh nao de hon.
# loai_qua: muc tang tach theo loai qua (cho hinh). lau: vi sao diem khong co ho hang cua luot 45 epoch thap hon 15 epoch.
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import phan_tich_goi_cd as pc, phan_tich_goi_G as pg
from chon_xem_nhan import L, R, nap

LAN, HAT = int(os.environ.get("DG37_LAN", 10000)), 20261230; r2 = lambda v: round(float(v), 2); MANG2 = ("r18", "cnx")


def rut_cum(ma, lan):
    """Trong so rut lai cum, hang 0 la du lieu that. Tra ve ham (a, b) -> khoi hang a..b."""
    C = ma.max() + 1; rng = np.random.default_rng(HAT)
    for a in range(0, lan + 1, 500):
        b = min(lan + 1, a + 500); W = np.bincount((rng.integers(0, C, (b - a, C)) + np.arange(b - a)[:, None] * C).ravel(), minlength=(b - a) * C).reshape(b - a, C).astype(np.float32)
        if a == 0:
            W[0] = 1
        yield a, b, W


def f1_lop(D, ma, cot, lan=LAN, w=None):
    """F1 (%) tung lop, moi cap chia: (lan + 1, 10, 24). cot: danh sach (ten cot du doan, trong so tung hang)."""
    F = np.full((lan + 1, 10, 24), np.nan, np.float32); y = D.y.to_numpy(); cap = D.cap.to_numpy(); T = []
    for k in range(10):
        s = np.flatnonzero(cap == k); i = np.arange(len(s)); tp, mau = np.zeros((len(s), 24), np.float32), np.zeros((len(s), 24), np.float32)
        for ten, h in cot:
            p, hh = D[ten].to_numpy()[s], h[s]; np.add.at(tp, (i, y[s]), hh * (p == y[s])); np.add.at(mau, (i, y[s]), hh); np.add.at(mau, (i, p), hh)
        T.append((ma[s], tp, mau))
    for a, b, W in rut_cum(ma, lan):
        for k, (j, tp, mau) in enumerate(T):
            Wk = W[:, j]; m = Wk @ mau; F[a:b, k] = 200 * np.divide(Wk @ tp, m, out=np.zeros_like(m), where=m > 0)
    return F


def tom(v):
    """v (lan + 1, 10): uoc luong va khoang 95% rut lai ca cum lan cap chia."""
    i = np.random.default_rng(HAT + 1).integers(0, 10, (len(v) - 1, 10)); q = np.percentile(np.take_along_axis(v[1:], i, 1).mean(1), [2.5, 97.5]); return [r2(v[0].mean()), r2(q[0]), r2(q[1])]


def chung():
    nd, cum, loai, y, D, M = nap(); _, ma = np.unique(cum[D.vt.to_numpy()], return_inverse=True); lop = np.array(sorted(set.intersection(*[set(g.y) for _, g in D.groupby("cap")]))); r = (D.muc != "khong").to_numpy(); w = D.w.to_numpy(float)
    co = lambda m, z: [(f"{m}_{z}", w * r), (m + "_1", .5 * w * ~r), (m + "_2", .5 * w * ~r)]; return nd, cum, loai, D, ma, lop, r, w, co


def xoa():
    nd, cum, loai, D, ma, lop, r, w, co = chung(); Z = np.load(L / "goi_cd" / "chia_cd.npz"); G, _, _ = pg.doc(R / "goi_G"); D["thuong"] = 0
    for k in range(10):
        s = D.cap == k; te = Z[f"{k:02d}__test"].astype(int); D.loc[s, "thuong"] = G["G2", k, "r18_24_tc", "thuong"]["doan"].astype(int)[np.searchsorted(te, D.vt[s])]
    A, B = f1_lop(D, ma, [("thuong", w)]), f1_lop(D, ma, [("thuong", w * ~r)]); C, K = f1_lop(D, ma, co("r18", "co")), f1_lop(D, ma, co("r18", "kh")); ra = {}; ten = lambda c: f"{loai[c // 2]}|{'hong' if c % 2 else 'tuoi'}"
    n = np.array([[((D.cap == k) & (D.y == c) & ~r).sum() for c in lop] for k in range(10)]); ra["anh_con_lai_moi_lan_chia_[trung_binh,it_nhat]"] = {ten(c): [r2(n[:, i].mean()), int(n[:, i].min())] for i, c in enumerate(lop)}
    g = (A[0] - B[0]).mean(0)[lop]; ra["phan_gop_vao_cu_giam_%"] = {ten(c): r2(100 * v / g.sum()) for c, v in sorted(zip(lop, g), key=lambda z: -z[1])}
    for t, X in (("22_lop", lop), ("bo_dau_bap", np.array([c for c in lop if loai[c // 2] != "Okra"]))):
        m = lambda F: F[..., X].mean(-1); d, u = m(A) - m(B), m(C) - m(K); ra[t] = {"giam": tom(d), "muc_tang": tom(u), "giam_tru_tang": tom(d - u), "ti_so": r2(d[0].mean() / u[0].mean())}
    g_ = (D.y // 2 != loai.index("Okra")).to_numpy(); X = np.array([c for c in lop if loai[c // 2] != "Okra"]); f = lambda cot: f1_lop(D, ma, [(t, h * g_) for t, h in cot])[..., X].mean(-1); d, u = f([("thuong", w)]) - f([("thuong", w * ~r)]), f(co("r18", "co")) - f(co("r18", "kh")); ra["bo_han_anh_dau_bap"] = {"giam": tom(d), "muc_tang": tom(u), "giam_tru_tang": tom(d - u), "ti_so": r2(d[0].mean() / u[0].mean())}
    v13 = json.loads((R / "so_lieu_kiem_gop_y_v13.json").read_text(encoding="utf-8"))["tn3"]["xoa"]; ra["do_chinh_xac_(v13)"] = {"giam": v13["do_chinh_xac"]["giam_theo_cum"]["uoc"], "muc_tang": v13["do_chinh_xac"]["muc_tang"]["uoc"], "ti_so": r2(v13["do_chinh_xac"]["giam_theo_cum"]["uoc"][0] / v13["do_chinh_xac"]["muc_tang"]["uoc"][0])}; return ra


def nguon():
    """Bo A nam tron trong bo B, nen anh cua A ghi la A; anh chi co o B hoac C ghi theo bo do."""
    nd, cum, loai, D, ma, lop, r, w, co = chung(); t = pd.read_csv(R / "notebook_1" / "bam_ba_bo_cong_khai.csv", dtype=str); S = {b: set(g.sha256) for b, g in t.groupby("bo")}; sh = nd.sha256.to_numpy()[D.vt]; a, b, c = (np.array([x in S[k] for x in sh]) for k in ("sriramr", "swoyam2609", "muhriddin")); bo = np.where(a, "A", np.where(b, "B", "C")); ra = {}
    ra["ti_le_%"] = {n: {x: r2(100 * (bo[m] == x).mean()) for x in "ABC"} for n, m in (("lien_quan", r), ("doi_chung", ~r))}; y = D.y.to_numpy(); cap = D.cap.to_numpy()
    dung = np.mean([np.where(r, D[m + "_kh"] == y, ((D[m + "_1"] == y).astype(float) + (D[m + "_2"] == y)) / 2) for m in MANG2], 0)          # mo hinh chua thay anh ho hang
    ra["dung_khi_khong_co_ho_hang_%"] = {}
    for x in ("tat ca", "A", "B", "C"):
        s = np.ones(len(D), bool) if x == "tat ca" else bo == x; ra["dung_khi_khong_co_ho_hang_%"][x] = {"lien_quan": [r2(100 * dung[s & r].mean()), int((s & r).sum())], "doi_chung": [r2(100 * dung[s & ~r].mean()) if (s & ~r).any() else None, int((s & ~r).sum())]}
    for x in ("B", "C"):                                                                                                                   # cung bo, can them theo loai qua x nhan: trong so cua anh lien quan
        s = bo == x; e = y; nl, nd_ = (np.bincount(e[s & q], minlength=24).astype(float) for q in (r, ~r)); chung_ = (nl > 0) & (nd_ > 0); tr = nl * chung_ / (nl * chung_).sum(); V = np.zeros((LAN + 1, 10))
        dl, dd = (np.stack([np.bincount(ma[s & q] * 24 + e[s & q], v[s & q], (ma.max() + 1) * 24).reshape(-1, 24) for v in (dung, np.ones(len(D)))]).astype(np.float32) for q in (r, ~r)); u = []
        for a_, b_, W in rut_cum(ma, LAN):
            f = lambda M: np.divide(W @ M[0], W @ M[1], out=np.full((b_ - a_, 24), np.nan, np.float32), where=(W @ M[1]) > 0); h = f(dl) - f(dd); co_ = ~np.isnan(h) & chung_; u.append(100 * np.where(co_, h, 0) @ tr / np.maximum((co_ * tr).sum(1), 1e-9))
        u = np.concatenate(u); q = np.percentile(u[1:], [2.5, 97.5]); ra[f"cung_bo_{x}_can_theo_lop_lien_quan_tru_doi_chung"] = [r2(u[0]), r2(q[0]), r2(q[1])]
    return ra


def loai_qua():
    nd, cum, loai, D, ma, lop, r, w, co = chung(); U = np.mean([f1_lop(D, ma, co(m, "co")) - f1_lop(D, ma, co(m, "kh")) for m in MANG2], 0); K = np.mean([f1_lop(D, ma, co(m, "kh"), 1) for m in MANG2], 0)[0].mean(0); y = D.y.to_numpy(); kh = pd.read_csv(L / "xem_nhan_khoa.csv").set_index("ma"); a, b = (pd.read_csv(R / "xem_nhan" / f"xem_nhan_{n}.csv").set_index("ma").loc[kh.index] for n in ("nguoi_1", "nguoi_2")); ls = kh.nhom == "luon_sai"; ng = (a.trang_thai == b.trang_thai) & (a.trang_thai != "KhongChac") & (a.trang_thai != kh.nhan)
    cham = pd.read_csv(L / "goi_cd" / "cham_cd.csv"); ten_ = pd.Series(cham.cung_ten.to_numpy(), pd.MultiIndex.from_arrays([cham.cap, cham.vt])); ct = ten_.loc[list(zip(D.cap, D.vt))].to_numpy() == 1; ra = {}; tong = U[0][:, lop].mean()
    for i, q in enumerate(loai):
        X = np.array([c for c in lop if c // 2 == i])
        if not len(X):
            continue
        m = r & (y // 2 == i); sai = np.mean([D[k + "_kh"].to_numpy()[m] != y[m] for k in MANG2]); sai_co = np.mean([D[k + "_co"].to_numpy()[m] != y[m] for k in MANG2]); nguoc = np.mean([(D[k + "_kh"].to_numpy()[m] != y[m]) & (D[k + "_kh"].to_numpy()[m] // 2 == i) for k in MANG2]); g = nd.loai.to_numpy()[D.vt] == q
        tt = {"tuoi" if c % 2 == 0 else "hong": {"loi_khong_ho_hang_%": r2(100 * np.mean([D[k + "_kh"].to_numpy()[r & (y == c)] != c for k in MANG2])), "loi_co_ho_hang_%": r2(100 * np.mean([D[k + "_co"].to_numpy()[r & (y == c)] != c for k in MANG2])), "luot_cham": int((r & (y == c)).sum()), "anh_khac_nhau": int(D.vt[r & (y == c)].nunique())} for c in X}
        ra[q] = {"muc_tang_F1": tom(U[..., X].mean(-1)), "phan_gop_%": r2(100 * U[0][:, X].sum() / (tong * U.shape[1] * len(lop))), "F1_khong_ho_hang": r2(K[X].mean()), "loi_khong_%": r2(100 * sai), "loi_co_%": r2(100 * sai_co), "trong_do_dung_qua_nguoc_tuoi_hong_%": r2(100 * nguoc), "chac_theo_ten_%": r2(100 * ct[m].mean()), **tt, "anh_trong_ca_ba_bo": int((nd.loai == q).sum()), "cum": int(len(np.unique(cum[(nd.loai == q).to_numpy()]))), "xem_nhan_[luon_sai,nhan_tuoi_hong_sai]": [int((ls & (kh.loai == q)).sum()), int((ls & ng & (kh.loai == q)).sum())]}
    ra["tong"] = r2(tong); return ra


def lau():
    """Luot 45 epoch co tap kiem dinh (goi H) so voi 15 epoch (goi C+D), ResNet18 24 lop, cung anh cham."""
    nd, cum, loai, D, ma, lop, r, w, co = chung(); H = np.load(L / "goi_h" / "chia_h.npz"); X = (D.muc == "X").to_numpy(); ra = {}; ep, val, F45 = [], [], np.zeros((10, 45, 2)); Z = np.load(L / "goi_cd" / "chia_cd.npz"); bot = []
    for t in "12":
        for n in ("tot", "cuoi", "e15"):
            D[f"{n}_{t}"] = 0
    for k in range(10):
        s = np.flatnonzero((D.cap == k).to_numpy()); c = np.sort(D.vt.to_numpy()[s]); j = np.searchsorted(c, D.vt.to_numpy()[s]); E = {}          # doan_epoch xep theo vi tri anh tang dan
        for t in "12":
            q = np.load(R / "goi_H" / f"H2__TN3{k:02d}__ResNet18__train{t}" / "du_doan.npz"); e = int(np.argmax(q["val"])); ep.append(e + 1); val.append([float(q["val"][e]), float(q["val"][-1])]); E[t] = q["doan_epoch"].astype(int)[:, j]; bot.append(1 - len(np.setdiff1d(Z[f"{k:02d}__{t}"], H[f"val__{k:02d}"])) / len(Z[f"{k:02d}__{t}"]))
            for n, v in (("tot", e), ("cuoi", 44), ("e15", 14)):
                D.loc[D.index[s], f"{n}_{t}"] = E[t][v]
    for n in ("tot", "cuoi", "e15"):
        D[n + "_kh"], D[n + "_co"] = np.where(X, D[n + "_1"], D[n + "_2"]), np.where(X, D[n + "_2"], D[n + "_1"])
    m = lambda n, z: f1_lop(D, ma, co(n, z))[..., lop].mean(-1); goc = {z: m("r18", z) for z in ("co", "kh")}; b2 = {z: m("r18b", z) for z in ("co", "kh")}; ra["tap_hoc_bot_di_%"] = r2(100 * np.mean(bot)); ra["epoch_duoc_chon"] = {"tung_luot": ep, "trung_vi": float(np.median(ep)), "diem_kiem_dinh_tot_nhat_va_cuoi": [r2(v) for v in np.mean(val, 0)]}
    for n in ("tot", "cuoi"):
        q = {z: m(n, z) for z in ("co", "kh")}; ra[n] = {"diem_[co,khong]": [r2(q[z][0].mean()) for z in ("co", "kh")], "khong_ho_hang_45_tru_15": tom(q["kh"] - goc["kh"]), "co_ho_hang_45_tru_15": tom(q["co"] - goc["co"])}
        ra[n] |= {"tung_cap_khong_45_tru_15": [r2(v) for v in (q["kh"] - goc["kh"])[0]]}
    ra["hat_giong_2_tru_hat_giong_1_khong_ho_hang"] = tom(b2["kh"] - goc["kh"]); y = D.y.to_numpy(); d = {n: [r2(100 * (D[n + "_kh"].to_numpy()[r] == y[r]).mean()), r2(50 * ((D[n + "_1"].to_numpy()[~r] == y[~r]).mean() + (D[n + "_2"].to_numpy()[~r] == y[~r]).mean()))] for n in ("r18", "tot", "cuoi")}; ra["dung_%_[lien_quan_khong_ho_hang,doi_chung]"] = d; return ra


def lam(t):
    return globals()[t]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); V = ("xoa", "nguon", "loai_qua", "lau")
    with ProcessPoolExecutor(4) as ex:
        ra = {"ghi_chu": "Thăm dò, viết sau khi thấy mọi kết quả. Thí nghiệm thứ hai, 24 lớp. [ước lượng, cận dưới, cận trên 95%], điểm phần trăm.", **dict(zip(V, ex.map(lam, V)))}
    if LAN == 10000:
        (R / "so_lieu_kiem_gop_y_v16.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in ra.items():
        print(k, json.dumps(v, ensure_ascii=False) if not isinstance(v, dict) else "\n   ".join([""] + [f"{a}: {json.dumps(b, ensure_ascii=False)}" for a, b in v.items()]))
