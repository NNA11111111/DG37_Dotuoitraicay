# DG37 - doc cau tra loi cua nguoi xem nhan, theo 1_du_lieu/KE_HOACH_XEM_NHAN.md. Chay: python -B phan_tich_xem_nhan.py [thu muc]  ->  <thu muc>/ket_qua_xem_nhan.json
import glob, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from chon_xem_nhan import L, R, nap
sys.stdout.reconfigure(encoding="utf-8"); V = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "xem_nhan"; DAT, KC = 34, "KhongChac"


def f1(y, p, w, lop):
    e = y == p; tp, n = np.bincount(y[e], w[e], 24), np.bincount(y, w, 24) + np.bincount(p, w, 24); return (200 * np.divide(tp, n, out=np.zeros(24), where=n > 0))[lop].mean()


def tang(D, lop):
    """Muc tang trung binh cua hai mang 24 lop, trung binh muoi cap chia; anh doi chung lay trung binh hai mo hinh."""
    ra = []
    for m in ("r18", "cnx"):
        for _, d in D.groupby("cap"):
            r = (d.muc != "khong").to_numpy(); y, w = d.y.to_numpy(), d.w.to_numpy(); g = lambda z: f1(np.r_[y[r], y[~r], y[~r]], np.r_[d[f"{m}_{z}"].to_numpy()[r], d[m + "_1"].to_numpy()[~r], d[m + "_2"].to_numpy()[~r]], np.r_[w[r], .5 * w[~r], .5 * w[~r]], lop); ra.append(g("co") - g("kh"))
    return round(float(np.mean(ra)), 3)


def kappa(a, b):
    p = np.mean(a == b); e = sum(np.mean(a == c) * np.mean(b == c) for c in set(a) | set(b)); return round(float((p - e) / (1 - e)), 3) if e < 1 else 1.


K = pd.read_csv(L / "xem_nhan_khoa.csv").set_index("ma"); F = [f for f in sorted(glob.glob(str(V / "xem_nhan_*.csv"))) if "_dang_do" not in f]; assert F, f"chưa có tệp xem_nhan_<tên>.csv nào trong {V}"
import hashlib; MD, MK = (hashlib.sha256((L / t).read_bytes()).hexdigest()[:16] for t in ("xem_nhan_danh_sach.csv", "KE_HOACH_XEM_NHAN.md")); N, ra = {}, {"nguoi": {}}; dc = K.nhom == "doi_chung"
for f in F:
    t = pd.read_csv(f).set_index("ma"); assert (t.ma_danh_sach == MD).all() and (t.ma_ke_hoach == MK).all() and set(t.index) == set(K.index), f"{f}: sai danh sách, sai kế hoạch hoặc chưa đủ ảnh"; t = t.loc[K.index]; ten = t.nguoi.iloc[0]; dung = int((t.trang_thai == K.nhan)[dc].sum()); N[ten] = t
    ra["nguoi"][ten] = {"dung_tuoi_hong_tren_40_doi_chung": dung, "dung_loai_qua_tren_40_doi_chung": int((t.loai == K.loai)[dc].sum()), "dat": dung >= DAT, "da_thay_nhan": bool(t.da_thay_nhan.iloc[0]), "giay_trung_vi": float(t.giay.median()), "khong_chac_tuoi_hong": int((t.trang_thai == KC).sum())}
dat = [n for n in N if ra["nguoi"][n]["dat"]]; ra["so_nguoi_dat"] = len(dat)
if len(N) >= 2:
    a, b = (N[n] for n in list(N)[:2]); ra["dong_thuan_tuoi_hong"] = {"ti_le_%": round(100 * float((a.trang_thai == b.trang_thai).mean()), 1), "kappa": kappa(a.trang_thai.to_numpy(), b.trang_thai.to_numpy())}
if dat:
    T = [N[n] for n in dat[:2]]; ro = lambda c: np.all([t[c] == T[0][c] for t in T], 0) & (T[0][c] != KC).to_numpy(); s_tt, s_l = ro("trang_thai") & (T[0].trang_thai != K.nhan).to_numpy(), ro("loai") & (T[0].loai != K.loai).to_numpy(); dung = np.all([(t.trang_thai == K.nhan) & (t.loai == K.loai) for t in T], 0)
    ra["nhan"] = {g: {"so_anh": int(m.sum()), "sai_tuoi_hong": int((s_tt & m).sum()), "sai_loai_qua": int((s_l & m).sum()), "nhan_sai": int(((s_tt | s_l) & m).sum()), "nhan_dung": int((dung & m).sum()), "chua_ro": int((~(s_tt | s_l) & ~dung & m).sum())} for g, m in (("luon_sai", (~dc).to_numpy()), ("doi_chung", dc.to_numpy()))}
    ra["cac_anh_nhan_sai"] = [{"ma": m, "nhom": K.nhom[m], "nhan_goc": f"{K.loai[m]}/{K.nhan[m]}", "nguoi_xem": f"{T[0].loai[m]}/{T[0].trang_thai[m]}"} for m in K.index[s_tt | s_l]]
    _, _, loai, _, D, _ = nap(); lop = sorted(set.intersection(*[set(g.y) for _, g in D.groupby("cap")])); moi = {}
    for i, m in enumerate(K.index):
        if s_tt[i] or s_l[i]: moi[K.vt[m]] = 2 * loai.index(T[0].loai[m] if s_l[i] else K.loai[m]) + int((T[0].trang_thai[m] if s_tt[i] else K.nhan[m]) == "Rotten")
    E = D.copy(); E["y"] = [moi.get(v, y) for v, y in zip(D.vt, D.y)]; ra["muc_tang_24_lop"] = {"trong_bai": tang(D, lop), "bo_anh_nhan_sai": tang(D[~D.vt.isin(list(moi))], lop), "sua_nhan_roi_cham_lai": tang(E, lop), "bo_moi_luot_cua_83_anh": tang(D[~D.vt.isin(K.vt[~dc])], lop)}
(V / "ket_qua_xem_nhan.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(ra, ensure_ascii=False, indent=1))
