# DG37 - tinh lai de kiem ba ban gop y cho v17 (29/12/2026). THAM DO, viet sau khi thay moi ket qua. Khong huan luyen, khong can anh.
# Chay: python -B kiem_gop_y_v17.py  ->  3_ket_qua/so_lieu_kiem_gop_y_v17.json      (vai phut, nhieu mang chay song song)
# xoa_ghep: do giam khi xoa anh co ho hang, tinh NGAY TREN HAI TAP TRAIN GHEP CAP (khong dung mo hinh thong thuong hoc nhieu anh hon), cho tung mang 24 lop.
#   Diem nhu chia ngau nhien = anh lien quan cham bang mo hinh DA thay ho hang, anh doi chung cham bang trung binh hai mo hinh. Xoa = chi con anh doi chung.
#   Theo do chinh xac: giam - muc tang = w x (dung o anh lien quan khi CHUA thay ho hang - dung o anh doi chung), w la ti trong anh lien quan. Dang thuc dung tuyet doi, ma tu kiem.
#   Truong hop chung (anh con lai van co the co ho hang): giam - muc tang = w x (a_xoa - a_con) - muc tang con lai o anh khong bi xoa; a tinh bang mo hinh CHUA thay ho hang. bo_B dung dang nay (chi xoa tep giong het).
# bo_B: cach chia co san cua bo B, tinh tren cap mo hinh. bai_34: ap dang thuc vao so da dang cua Kesimal va Ozcan (muc 4.1 cua bai ho, mo hinh tham chieu, hat giong 42).
# vai_mang: phan muc tang den tu anh ma 0, 1, 2, 3 hay ca 4 mang doan sai khi chua thay ho hang (phan xem nhan chi xem nhom ca 4).
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
from chon_xem_nhan import L, R, nap
from dg37_goi1_phan_tich import t_hieu_chinh

LAN, HAT = int(os.environ.get("DG37_LAN", 10000)), 20261231; r2 = lambda v: round(float(v), 3); MANG = ("r18", "cnx", "mbv2", "r18b", "vit")


def bang():
    nd, cum, loai, y, D, M = nap(); lop = np.array(sorted(set.intersection(*[set(g.y) for _, g in D.groupby("cap")]))); Z = np.load(L / "goi_cd" / "chia_cd.npz"); X = (D.muc == "X").to_numpy()
    for t in "12":
        D["vit_" + t] = -1
    for k in range(5):                                                           # goi V chi co nam cach chia
        s = np.flatnonzero((D.cap == k).to_numpy()); te = Z[f"{k:02d}__test"].astype(int); j = pd.Series(np.arange(len(te)), te)[D.vt.to_numpy()[s]].to_numpy()
        for t in "12":
            D.loc[D.index[s], "vit_" + t] = np.load(R / "goi_V" / f"cap{k:02d}__vit_24_tc__train{t}" / "du_doan.npz")["doan"].astype(int)[j]
    D["vit_kh"], D["vit_co"] = np.where(X, D.vit_1, D.vit_2), np.where(X, D.vit_2, D.vit_1); ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in range(10)])); return nd, cum, D, lop, ti


def dem(D, cum, cap, cot, kieu):
    """cot: danh sach (ten cot, trong so tung hang). Tra ve (lan + 1, so cap): Macro-F1 (tren cac lop cho truoc) hoac do chinh xac (%)."""
    _, ma = np.unique(cum[D.vt.to_numpy()], return_inverse=True); C = ma.max() + 1; rng = np.random.default_rng(HAT); y = D.y.to_numpy(); K = D.cap.to_numpy(); T = []; ra = np.zeros((LAN + 1, len(cap)), np.float32)
    for k in cap:
        s = np.flatnonzero(K == k); i = np.arange(len(s)); tp, th, do = (np.zeros((len(s), 24), np.float32) for _ in range(3))
        for ten, h in cot:
            p, hh = D[ten].to_numpy()[s], h[s]; np.add.at(tp, (i, y[s]), hh * (p == y[s])); np.add.at(th, (i, y[s]), hh); np.add.at(do, (i, p), hh)
        T.append((ma[s], tp, th, do))
    for a in range(0, LAN + 1, 500):
        b = min(LAN + 1, a + 500); W = np.bincount((rng.integers(0, C, (b - a, C)) + np.arange(b - a)[:, None] * C).ravel(), minlength=(b - a) * C).reshape(b - a, C).astype(np.float32)
        if a == 0:
            W[0] = 1
        for j, (m, tp, th, do) in enumerate(T):
            w = W[:, m]; x, t = w @ tp, w @ th
            if isinstance(kieu, str):
                ra[a:b, j] = 100 * x.sum(1) / t.sum(1)
            else:
                g = t + w @ do; ra[a:b, j] = 200 * np.divide(x, g, out=np.zeros_like(x), where=g > 0)[:, kieu].mean(1)
    return ra


def tom(v, ti=None):
    n = v.shape[1]; i = np.random.default_rng(HAT + 1).integers(0, n, (len(v) - 1, n)); q = np.percentile(np.take_along_axis(v[1:], i, 1).mean(1), [2.5, 97.5]); ra = [r2(v[0].mean()), r2(q[0]), r2(q[1])]; return {"uoc": ra, "t": t_hieu_chinh(v[0].astype(float), ti), "so_cap_duong": int((v[0] > 0).sum())} if ti else ra


def xoa_ghep(m):
    nd, cum, D, lop, ti = bang(); cap = list(range(5 if m == "vit" else 10)); D = D[D.cap.isin(cap)].reset_index(drop=True); r = (D.muc != "khong").to_numpy(); w = D.w.to_numpy(float); dc = [(m + "_1", .5 * w * ~r), (m + "_2", .5 * w * ~r)]; ra = {"so_cach_chia": len(cap), "ti_trong_lien_quan_%": r2(100 * np.mean([w[r & (D.cap == k)].sum() / w[D.cap == k].sum() for k in cap]))}
    for ten, kieu in (("macro_f1", lop), ("do_chinh_xac", "acc")):
        f = lambda cot: dem(D, cum, cap, cot, kieu); truoc, sach, sau = f([(m + "_co", w * r), *dc]), f([(m + "_kh", w * r), *dc]), f(dc); g, t = truoc - sau, truoc - sach
        ra[ten] = {"truoc_khi_xoa": r2(truoc[0].mean()), "sau_khi_xoa": r2(sau[0].mean()), "khong_ho_hang": r2(sach[0].mean()), "giam": tom(g, ti), "muc_tang": tom(t, ti), "giam_tru_tang": tom(g - t, ti), "ti_so": r2(g[0].mean() / t[0].mean())}
    lq, dcx = dem(D, cum, cap, [(m + "_kh", w * r)], "acc"), dem(D, cum, cap, dc, "acc"); d = lq - dcx; ti_w = np.array([w[r & (D.cap == k)].sum() / w[D.cap == k].sum() for k in cap]); ra["dung_o_anh_lien_quan_khi_chua_thay"], ra["dung_o_anh_doi_chung"], ra["chenh_do_kho"] = r2(lq[0].mean()), r2(dcx[0].mean()), tom(d, ti)
    a = f([(m + "_co", w * r), *dc])[0] - f(dc)[0]; b = f([(m + "_co", w * r), *dc])[0] - f([(m + "_kh", w * r), *dc])[0]; assert np.abs((a - b) - ti_w * d[0]).max() < 1e-3, "đẳng thức không khớp"
    ok = nd.loai.to_numpy()[D.vt] != "Okra"; E = D[ok].reset_index(drop=True); re, we = (E.muc != "khong").to_numpy(), E.w.to_numpy(float); de = [(m + "_1", .5 * we * ~re), (m + "_2", .5 * we * ~re)]; okra = sorted(nd.loai.unique()).index("Okra"); g20 = lambda cot, kieu: dem(E, cum, cap, cot, kieu)[0].mean(); ra["bo_dau_bap_ti_so"] = {}
    for ten, kieu in (("macro_f1", np.array([c for c in lop if c // 2 != okra])), ("do_chinh_xac", "acc")):
        t0 = g20([(m + "_co", we * re), *de], kieu); ra["bo_dau_bap_ti_so"][ten] = [r2(t0 - g20(de, kieu)), r2(t0 - g20([(m + "_kh", we * re), *de], kieu)), r2((t0 - g20(de, kieu)) / (t0 - g20([(m + "_kh", we * re), *de], kieu)))]
    y = D.y.to_numpy(); s_co, s_kh = (D[m + "_co"].to_numpy() != y), (D[m + "_kh"].to_numpy() != y); s_dc = ((D[m + "_1"].to_numpy() != y) * 1. + (D[m + "_2"].to_numpy() != y)) / 2; tong_kh, tong_co = (w * np.where(r, z, s_dc) for z in (s_kh, s_co)); ra["loi_bi_che_%"] = {"tren_anh_lien_quan": r2(100 * (1 - s_co[r].sum() / s_kh[r].sum())), "tren_moi_anh_cham": r2(100 * (1 - tong_co.sum() / tong_kh.sum()))}; return ra


def vai_mang(_):
    """Hai ban gop y noi: chi xem nhan anh ma ca bon mang deu sai. O day do phan muc tang den tu anh ma 1, 2, 3 hay 4 mang doan sai khi chua thay ho hang (trung binh ResNet18 va ConvNeXt-Tiny, tinh theo so loi duoc sua)."""
    nd, cum, D, lop, ti = bang(); q = D[D.muc != "khong"]; y = q.y.to_numpy(); n = sum((q[m + "_kh"].to_numpy() != y).astype(int) for m in ("r18", "cnx", "mbv2", "r18b")); w = q.w.to_numpy(float); s = sum(((q[m + "_co"].to_numpy() == y) * 1. - (q[m + "_kh"].to_numpy() == y)) for m in ("r18", "cnx")) / 2; ra = {}
    for k in range(5):
        i = n == k; ra[f"{k}_mang_sai"] = {"luot": int(i.sum()), "anh": int(q.vt[i].nunique()), "phan_gop_vao_muc_tang_do_chinh_xac_%": r2(100 * (w * s)[i].sum() / (w * s).sum())}
    return ra


def bo_B(_):
    """Xoa tep giong het khoi thu muc test co san cua bo B, tinh tren cap mo hinh (nam lan chia doi x hai mang)."""
    import dg37_goi_H as gh
    nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); cum = np.load(L / "goi_cd" / "chia_cd.npz")["cum"]; H = np.load(L / "goi_h" / "chia_h.npz"); q = pd.read_csv(L / "goi_h" / "cham_h.csv"); q = q[q.bo == "B"]; te = np.unique(H["B__goc_test_tep"]); y = gh.nhan(nd, H, ("H1", "B", 0, "", ""))[0][te]; _, cm = np.unique(cum[te], return_inverse=True); C = cm.max() + 1; rng = np.random.default_rng(HAT); W = np.bincount((rng.integers(0, C, (LAN + 1, C)) + np.arange(LAN + 1)[:, None] * C).ravel(), minlength=(LAN + 1) * C).reshape(LAN + 1, C).astype(np.float32); W[0] = 1; S = {}
    for r in range(gh.SO_DOI):
        g = q[q.lan == r]; j = np.searchsorted(te, g.vt.values); w = g.trong_so.values.astype(float); X = g.muc.values == "X"; by = g.kieu.values == "byte"
        for m in gh.MANG:
            a, b = (np.load(R / "goi_H" / gh.ten_luot("H1", "B", r, m, t) / "du_doan.npz")["doan"].astype(int)[j] for t in "12"); d = {"co": np.where(X, b, a) == y[j], "kh": np.where(X, a, b) == y[j]}
            for n, s in (("xoa", by), ("con", ~by), ("het", by | True)):
                u = W @ np.bincount(cm[j], w * s, C).astype(np.float32); S.setdefault((n, "w"), []).append(u)
                for t in d:
                    S.setdefault((n, t), []).append(100 * (W @ np.bincount(cm[j], w * s * d[t], C).astype(np.float32)) / u)
    S = {k: np.stack(v, 1).reshape(LAN + 1, gh.SO_DOI, 2).mean(2) for k, v in S.items()}; w = S["xoa", "w"] / S["het", "w"]; g, t = S["het", "co"] - S["con", "co"], S["het", "co"] - S["het", "kh"]; kho, con = S["xoa", "kh"] - S["con", "kh"], S["con", "co"] - S["con", "kh"]; assert abs((g - t - w * kho + con)[0]).max() < .02, "đẳng thức không khớp"
    return {"ti_trong_bi_xoa_%": r2(100 * w[0].mean()), "dung_o_anh_bi_xoa_khi_chua_thay": r2(S["xoa", "kh"][0].mean()), "dung_o_anh_con_lai_khi_chua_thay": r2(S["con", "kh"][0].mean()), "chenh_do_kho": tom(kho), "muc_tang_con_o_anh_con_lai": tom(con), "truoc_khi_xoa": r2(S["het", "co"][0].mean()), "sau_khi_xoa": r2(S["con", "co"][0].mean()), "giam": tom(g), "muc_tang": tom(t), "giam_tru_tang": tom(g - t), "giam_neu_anh_con_lai_het_ho_hang": tom(S["het", "co"] - S["con", "kh"])}


def bai_34():
    n1, n2, a1, a0, c1, c0 = 614, 390, 91.9, 72.3, 87.7, 88.7; w = n1 / (n1 + n2); truoc, sach = w * a1 + (1 - w) * c1, w * a0 + (1 - w) * c0; return {"ti_trong_bi_xoa_%": r2(100 * w), "truoc_khi_xoa": r2(truoc), "sau_khi_xoa": c1, "khong_ho_hang": r2(sach), "giam": r2(truoc - c1), "muc_tang": r2(truoc - sach), "giam_tru_tang": r2(sach - c1), "tu_dang_thuc": r2(w * (a0 - c0) - (c1 - c0)), "chenh_do_kho": r2(a0 - c0), "muc_tang_con_o_anh_con_lai": r2(c1 - c0)}


def lam(v):
    return globals()[v[0]](v[1])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); V = [("xoa_ghep", m) for m in MANG] + [("vai_mang", None), ("bo_B", None)]
    with ProcessPoolExecutor(3) as ex:
        kq = list(ex.map(lam, V))
    ra = {"ghi_chu": "Thăm dò, viết sau khi thấy mọi kết quả. Thí nghiệm thứ hai, 24 lớp. [ước lượng, cận dưới, cận trên 95%], điểm phần trăm.", "xoa_ghep": dict(zip(MANG, kq[:5])), "vai_mang": kq[5], "bo_B": kq[6], "bai_34": bai_34()}
    if LAN == 10000:
        (R / "so_lieu_kiem_gop_y_v17.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    for m in MANG:
        x = ra["xoa_ghep"][m]; print(m, x["ti_trong_lien_quan_%"], x["dung_o_anh_lien_quan_khi_chua_thay"], x["dung_o_anh_doi_chung"], x["chenh_do_kho"], x["loi_bi_che_%"], x["bo_dau_bap_ti_so"]); [print("   ", t, x[t]) for t in ("macro_f1", "do_chinh_xac")]
    [print(t, json.dumps(ra[t], ensure_ascii=False)) for t in ("vai_mang", "bo_B", "bai_34")]
