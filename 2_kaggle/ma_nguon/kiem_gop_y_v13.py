# DG37 - tinh lai de kiem hai ban gop y cho v13. THAM DO, viet sau khi thay moi ket qua. Khong huan luyen, khong can anh.
# Chay: python -B kiem_gop_y_v13.py  ->  3_ket_qua/so_lieu_kiem_gop_y_v13.json      (vai phut, ba phan chay song song)
# a: xoa anh khoi test, do CUNG DON VI voi muc tang (moi cum mot anh, cung trong so). b: bo anh doi chung co ban khop SSCD, giu tong trong so tung nhom (loai qua, nhan).
# c: kiem hai nua cua cach chia co san bang SSCD. d: anh ma moi mang deu sai khi khong co ho hang (chan tren cho phan do nhan sai).
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import dg37_goi1_phan_tich as pt, dg37_goi_cd as cd, dg37_goi_H as gh, phan_tich_goi_cd as pc, phan_tich_goi_G as pg
from dg37_goi1_phan_tich import gop_cap, t_hieu_chinh, tom

O = MA.parents[1]; R = O / "3_ket_qua"; LAN, HAT, T = int(os.environ.get("DG37_LAN", 10000)), 20261228, 7500; r3 = lambda v: round(float(v), 3)


def bu(w, giu, nhom):
    """Bo hang khong giu, nhan trong so cac hang con lai de tong trong so moi nhom nhu cu. Nhom khong con hang nao thi mat (tra ve kem phan trong so mat)."""
    a, b = np.bincount(nhom, w), np.bincount(nhom, w * giu, len(np.bincount(nhom, w))); return w * giu * np.divide(a, b, out=np.zeros_like(a), where=b > 0)[nhom], 100 * a[b == 0].sum() / a.sum()


def rut(B, ma, cap, lop, C):
    """B[t][k] = (hang -> anh trong ma[k], ma tran thua). Tra ve {t: (lan + 1, so cap, 2: Macro-F1 va do chinh xac)}. Cum rut chung cho moi cap."""
    rng = np.random.default_rng(HAT); F = {t: np.zeros((LAN + 1, len(cap), 2), np.float32) for t in B}
    for a0 in range(0, LAN + 1, 500):
        s = min(500, LAN + 1 - a0); W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for j, k in enumerate(cap):
            Wk = W[:, ma[k]].T
            for t in B:
                x = (B[t][k].T @ Wk).T; L = x.shape[1] // 3; F[t][a0:a0 + s, j, 0] = pc.macro(x, lop[t] if isinstance(lop, dict) else lop); F[t][a0:a0 + s, j, 1] = 100 * x[:, :L].sum(1) / np.maximum(x[:, 2 * L:].sum(1), 1e-9)
    return F


def gon(v, ti=None):
    """v (lan + 1, cap)."""
    return {"uoc": tom(gop_cap(v[:, :, None], HAT + 1)[:, 0]), **({"t": t_hieu_chinh(v[0].astype(float), ti)} if ti else {})}


def tn3():
    nd, cum, Z, cham, _ = pc.nap(); P, cap, _ = pc.doc(R / "goi_cd"); G, _, _ = pg.doc(R / "goi_G"); S = np.load(R / "goi_F" / "do_giong_sscd.npz"); y24 = cd.nhan_lop(nd, 24); _, ma = np.unique(cum, return_inverse=True); C = ma.max() + 1; lop = np.array(sorted(set.intersection(*[set(y24[cham.vt[cham.cap == k]]) for k in cap])))
    B, M, dem, mat, con_lop, sai = {}, {}, {"lien_quan": [], "doi_chung": []}, [], [], []
    for k in cap:
        te = Z[f"{k:02d}__test"].astype(int); M[k] = ma[te]; g = cham[cham.cap == k]; j = np.searchsorted(te, g.vt.values); assert (te[j] == g.vt.values).all(); m, w = g.muc.values, g.trong_so.values.astype(float); dc = m == "khong"; X = m == "X"; y = y24[te]; nh = y[j]
        i = np.searchsorted(S[f"tn3_{k}_vt"], g.vt.values); u, v = S[f"tn3_{k}_train1"][i] >= T, S[f"tn3_{k}_train2"][i] >= T; chua = np.where(X, u, v); dem["lien_quan"].append(chua[~dc].mean()); dem["doi_chung"].append((u | v)[dc].mean()); g_dc, g_lq = ~(u | v), ~chua
        w1 = np.zeros(len(g)); w1[dc], q = bu(np.ones(dc.sum()), g_dc[dc], nh[dc]); mat.append(q); w2 = np.zeros(len(g)); w2[~dc], q2 = bu(w[~dc], g_lq[~dc], nh[~dc]); goc = np.where(dc, 1., w)
        ct = set(cum[np.setdiff1d(np.arange(len(nd)), te)].tolist()); lq_tep = np.array([c in ct for c in cum[te].tolist()]); o = G["G2", k, "r18_24_tc", "thuong"]["doan"]; al = np.arange(len(te)); con_lop.append(len(set(y[~lq_tep]) & set(lop)))
        them = lambda t, phan: B.setdefault(t, {}).update({k: pc.bang(y, phan, 24)})
        them("thuong|tep", [(al, o, np.ones(len(te)))]); them("thuong|tep_xoa", [(al[~lq_tep], o[~lq_tep], np.ones((~lq_tep).sum()))]); them("thuong|cum", [(j, o[j], goc)]); them("thuong|cum_xoa", [(j[dc], o[j[dc]], goc[dc])])
        H4 = {"r18": (P[k, "r18_24_tc", 1], P[k, "r18_24_tc", 2]), "cnx": (P[k, "cnx_24_tc", 1], P[k, "cnx_24_tc", 2]), "mbv2": (G["G3", k, "mbv2_24_tc", 1]["doan"], G["G3", k, "mbv2_24_tc", 2]["doan"]), "r18b": (G["G4", k, "r18_24_tc", 1]["doan"], G["G4", k, "r18_24_tc", 2]["doan"])}
        kh = {t: np.where(X, a[j], b[j]) for t, (a, b) in H4.items()}; co = {t: np.where(X, b[j], a[j]) for t, (a, b) in H4.items()}; tat = ~dc & np.all([kh[t] != nh for t in kh], 0); sai.append([tat.sum(), (~dc).sum(), *[(kh[t] != nh)[~dc].sum() for t in kh]]); w4 = np.where(dc, 0, w * ~tat)
        for t in ("r18", "cnx"):
            a, b = (p[j] for p in H4[t])
            for ten, wl, wd in (("goc", np.where(dc, 0, w), dc * 1.), ("bo_dc", np.where(dc, 0, w), w1), ("bo_ca_hai", w2, w1), ("bo_luon_sai", w4, dc * 1.)):
                for z, p in (("co", co[t]), ("khong", kh[t])):
                    them(f"{t}|{ten}|{z}", [(j[~dc], p[~dc], wl[~dc]), (j[dc], a[dc], .5 * wd[dc]), (j[dc], b[dc], .5 * wd[dc])])
            for ten, s in (("dc_khop", dc & ~g_dc), ("dc_khong_khop", dc & g_dc)):
                them(f"{t}|{ten}|1", [(j[s], a[s], np.ones(s.sum()))]); them(f"{t}|{ten}|2", [(j[s], b[s], np.ones(s.sum()))])
    F = rut(B, M, cap, lop, C); ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in cap])); D = lambda t, n, i=0: F[f"{t}|{n}|co"][..., i] - F[f"{t}|{n}|khong"][..., i]; TB = lambda n: (D("r18", n) + D("cnx", n)) / 2
    f = lambda a, i=0: F["thuong|" + a][..., i]; ra = {"kiem_goc": gon(TB("goc"), ti), "xoa": {}}
    for i, t in ((0, "macro_f1"), (1, "do_chinh_xac")):
        d1, d2, dl = f("tep", i) - f("tep_xoa", i), f("cum", i) - f("cum_xoa", i), D("r18", "goc", i); ra["xoa"][t] = {"giam_theo_tep": gon(d1), "giam_theo_cum": gon(d2), "muc_tang": gon(dl), "tep_tru_tang": gon(d1 - dl), "cum_tru_tang": gon(d2 - dl), "diem_[tep,tep_xoa,cum,cum_xoa]": [r3(f(a, i)[0].mean()) for a in ("tep", "tep_xoa", "cum", "cum_xoa")]}
    ra |= {"so_lop_con_anh_sau_khi_xoa": con_lop, "so_lop": len(lop), "phan_tram_khop_SSCD": {"lien_quan_trong_tap_kia": r3(100 * np.mean(dem["lien_quan"])), "doi_chung_trong_it_nhat_mot_tap": r3(100 * np.mean(dem["doi_chung"]))}, "bo_doi_chung_khop": {"TB24": gon(TB("bo_dc"), ti), "r18": gon(D("r18", "bo_dc"), ti), "cnx": gon(D("cnx", "bo_dc"), ti), "trong_so_mat_%": r3(np.mean(mat))}, "bo_ca_hai": {"TB24": gon(TB("bo_ca_hai"), ti)}, "bo_anh_moi_mang_deu_sai": {"TB24": gon(TB("bo_luon_sai"), ti), "tong_[anh,luot_cham,loi_tung_mang]": np.sum(sai, 0).tolist()},
           "doi_chung_chenh_hai_tap_do_chinh_xac": {n: gon((F[f"r18|{n}|1"][..., 1] - F[f"r18|{n}|2"][..., 1] + F[f"cnx|{n}|1"][..., 1] - F[f"cnx|{n}|2"][..., 1]) / 2) for n in ("dc_khop", "dc_khong_khop")}}
    return ra


def tn1():
    nd, y, noi, P, X_ = pt.doc_ket_qua(R / "notebook_3", R / "notebook_4"); q = X_["abc"][0].reset_index(drop=True); G, _, _ = pg.doc(R / "goi_G"); S = np.load(R / "goi_F" / "do_giong_sscd.npz"); Z = np.load(R / "notebook_3" / "chia.npz"); _, ma = np.unique(nd.cum.values, return_inverse=True); C = ma.max() + 1; cap = list(range(10)); B, M, mat, dem = {}, {}, [], []; lm = nd.loai.astype("category").cat.codes.values * 2 + y
    for k in cap:
        g = q[q.cap == k]; vt, w, dc = g.vt.values.astype(int), g.trong_so.values.astype(float), (g.muc == "khong").values; M[k] = ma[vt]; te = Z[f"test__{k:02d}"].astype(int); s = np.argsort(te); j = s[np.searchsorted(te[s], vt)]; assert (te[j] == vt).all(); s = np.argsort(S[f"tn1_{k}_vt"], kind="stable"); i = s[np.searchsorted(S[f"tn1_{k}_vt"][s], vt)]; assert (S[f"tn1_{k}_vt"][i] == vt).all()
        u, v = S[f"tn1_{k}_ro"][i] >= T, S[f"tn1_{k}_sach"][i] >= T; g_dc = ~(u | v); dem.append([(u | v)[dc].mean(), v[~dc].mean()]); w1 = w.copy(); w1[dc], z = bu(w[dc], g_dc[dc], lm[vt][dc]); mat.append(z); w2 = w1.copy(); w2[~dc], _ = bu(w[~dc], ~v[~dc], lm[vt][~dc]); al = np.arange(len(vt))
        for c in pt.CH5:
            o = G["G1", k, c.replace(" ", "__"), "thuong"]["doan"][j]; ro, sa = P["abc", k, "ro", c][noi[vt]], P["abc", k, "sach", c][noi[vt]]
            for t, p, x in (("thuong", o, w), ("thuong_xoa", o, w * dc), ("goc|ro", ro, w), ("goc|sach", sa, w), ("bo_dc|ro", ro, w1), ("bo_dc|sach", sa, w1), ("bo_ca_hai|ro", ro, w2), ("bo_ca_hai|sach", sa, w2)):
                B.setdefault(f"{c}|{t}", {})[k] = pc.bang(y[vt], [(al, p, x)], 2)
    F = rut(B, M, cap, np.arange(2), C); T4 = lambda t: np.mean([F[f"{c}|{t}"][..., 0] for c in pt.CH5[:4]], 0); T5 = lambda t: F[f"{pt.CH5[4]}|{t}"][..., 0]; ti = json.loads((R / "notebook_4" / "ket_qua_goi1.json").read_text(encoding="utf-8"))["abc"]["ti_le_test_train"]; ra = {"phan_tram_khop_SSCD_[doi_chung_it_nhat_mot_tap,lien_quan_tap_sach]": [r3(100 * z) for z in np.mean(dem, 0)], "trong_so_doi_chung_mat_%": r3(np.mean(mat))}
    for n, f in (("TB4", T4), ("toan_mang", T5)):
        d, x = f("goc|ro") - f("goc|sach"), f("thuong") - f("thuong_xoa"); ra[n] = {"muc_tang": gon(d, ti), "giam_theo_cum": gon(x), "cum_tru_tang": gon(x - d), "bo_doi_chung_khop": gon(f("bo_dc|ro") - f("bo_dc|sach"), ti), "bo_ca_hai": gon(f("bo_ca_hai|ro") - f("bo_ca_hai|sach"), ti)}
    return ra


def goi_h():
    nd, cum, Z, cham3, _ = pc.nap(); S = np.load(R / "goi_F" / "do_giong_sscd.npz"); a, b, d = (S[t].astype(int) for t in ("sscd_a", "sscd_b", "sscd")); loai = nd.loai.values; g = (d >= T) & (loai[a] == loai[b]); a, b = np.r_[a[g], b[g]], np.r_[b[g], a[g]]; n = len(nd); khop = lambda tr: np.isin(np.arange(n), a[np.isin(b, tr)])
    # kiem lai cach dem bang so da co cua thi nghiem 3 (11,39%)
    m3 = [];
    for k in range(10):
        q = cham3[(cham3.cap == k) & (cham3.muc != "khong")]; k1, k2 = khop(Z[f"{k:02d}__1"]), khop(Z[f"{k:02d}__2"]); X = q.muc.values == "X"; m3.append(np.where(X, k1[q.vt.values], k2[q.vt.values]))
    ra = {"kiem_tn3_%": r3(100 * np.concatenate(m3).mean())}; H = np.load(O / "1_du_lieu" / "goi_h" / "chia_h.npz"); cham = pd.read_csv(O / "1_du_lieu" / "goi_h" / "cham_h.csv")
    for bo in "BA":
        te = np.unique(H[f"{bo}__goc_test_tep"]); y_, K = gh.nhan(nd, H, ("H1", bo, 0, "", "")); y = y_[te]; q = cham[cham.bo == bo]; L = np.array(sorted(set(y_[q.vt]))); _, cm = np.unique(cum[te], return_inverse=True); B, tl = {}, []; mat = []
        for r in range(gh.SO_DOI):
            g = q[q.lan == r]; j = np.searchsorted(te, g.vt.values); w = g.trong_so.values.astype(float); X = g.muc.values == "X"; k1, k2 = (khop(H[f"{bo}{r}__{z}"])[g.vt.values] for z in "12"); chua, da = np.where(X, k1, k2), np.where(X, k2, k1); tl.append([da.mean(), chua.mean()]); ws, z = bu(w, ~chua, y[j]); mat.append(z); by = g.kieu.values == "byte"
            for m in gh.MANG:
                p1, p2, pg_ = (np.load(R / "goi_H" / gh.ten_luot("H1", bo, r, m, t) / "du_doan.npz")["doan"].astype(int)[j] for t in ("1", "2", "goc")); co, kh = np.where(X, p2, p1), np.where(X, p1, p2)
                for t, p, x in (("co", co, w), ("khong", kh, w), ("co|sach", co, ws), ("khong|sach", kh, ws), ("thuong", pg_, w), ("thuong_xoa", pg_, w * ~by)):
                    B.setdefault(f"{m}|{t}", {})[r] = pc.bang(y, [(j, p, x)], K)
        F = rut(B, {r: cm for r in range(gh.SO_DOI)}, range(gh.SO_DOI), L, cm.max() + 1); tb = lambda t, i: np.mean([F[f"{m}|{t}"][..., i] for m in gh.MANG], 0)
        ra[bo] = {"khop_SSCD_%_[tap_co,tap_khong_co]": [r3(100 * z) for z in np.mean(tl, 0)], "muc_tang": gon(tb("co", 0) - tb("khong", 0)), "muc_tang_anh_khong_khop": gon(tb("co|sach", 0) - tb("khong|sach", 0)), "diem_khong_co_anh_khong_khop": r3(tb("khong|sach", 0)[0].mean()), "trong_so_mat_%": r3(np.mean(mat))}
        if bo == "B":
            x, d = tb("thuong", 1) - tb("thuong_xoa", 1), tb("co", 1) - tb("khong", 1); ra[bo] |= {"xoa_theo_cum_do_chinh_xac": gon(x), "muc_tang_do_chinh_xac": gon(d), "cum_tru_tang": gon(x - d)}
    return ra


def lam(t):
    return globals()[t]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); V = ("tn1", "tn3", "goi_h")
    with ProcessPoolExecutor(3) as ex:
        ra = {"ghi_chu": "Thăm dò, viết sau khi thấy mọi kết quả. [ước lượng, cận dưới, cận trên 95%], điểm phần trăm.", **dict(zip(V, ex.map(lam, V)))}
    if LAN == 10000:
        (R / "so_lieu_kiem_gop_y_v13.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ra, ensure_ascii=False, indent=0))
