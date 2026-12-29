# DG37 - tinh lai de kiem ba ban gop y cho v18 (29/12/2026). THAM DO, viet sau khi thay moi ket qua. Khong huan luyen, khong can anh.
# Chay: python -B kiem_gop_y_v18.py  ->  3_ket_qua/so_lieu_kiem_gop_y_v18.json      (vai phut, nhieu phan chay song song)
# muop_dang: vi sao hai lop muop dang khong duoc cham. Dem anh goc theo TEN TEP, khong dung may do.
# dc_sach: xoa anh so voi muc tang nhu kiem_gop_y_v17, nhung bo them anh doi chung ma SSCD thay co anh giong trong it nhat mot tap train (can lai trong so theo loai qua x nhan).
# chac: chi ban sao chac chan. Sau lop cua bo A (tao, chuoi, cam), anh lien quan noi bang TEN TEP, anh doi chung cung sau lop. Khong dung may do de chon anh lien quan.
# nhan: neu nhung anh ma mot den ba mang doan sai cung co nhan sai voi ti le nhu 83 anh da xem thi muc tang con bao nhieu. Gia su nhan dung la lop ma da so mang CHUA thay ho hang doan.
import json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import kiem_gop_y_v17 as k17
from chon_xem_nhan import L, R

T, r2, M4 = 7500, lambda v: round(float(v), 3), ("r18", "cnx", "mbv2", "vit")


def muop_dang(_):
    nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); cum = np.load(L / "goi_cd" / "chia_cd.npz")["cum"]; b = (nd.loai == "BitterGourd").to_numpy(); ra = {"anh": int(b.sum())}
    for n in ("Fresh", "Rotten"):
        s = b & (nd.nhan == n).to_numpy(); t = nd.cum_ten[s].value_counts(); c = pd.Series(cum[s]).value_counts(); trung = pd.DataFrame({"t": nd.cum_ten[s].to_numpy(), "c": cum[s]}).drop_duplicates(); ra[n] = {"anh": int(s.sum()), "anh_goc_theo_ten": len(t), "ban_moi_anh_goc": [int(t.min()), int(t.max())], "cum": len(c), "moi_cum_dung_mot_anh_goc": bool(len(trung) == len(t) == len(c)), "cum_nho_nhat_%": r2(100 * c.min() / s.sum())}
    ra["anh_goc"] = sum(ra[n]["anh_goc_theo_ten"] for n in ("Fresh", "Rotten")); return ra


def xoa(D, cum, m, lop, ti, r, w):
    """Giam va muc tang tren cap mo hinh, theo do chinh xac va Macro-F1; w la trong so tung hang."""
    cap = sorted(D.cap.unique()); dc = [(m + "_1", .5 * w * ~r), (m + "_2", .5 * w * ~r)]; f = lambda cot, kieu: k17.dem(D, cum, cap, cot, kieu); ra = {"anh_lien_quan_va_doi_chung_moi_cap": [r2(sum((r & (w > 0) & (D.cap == k)).sum() for k in cap) / len(cap)), r2(sum((~r & (w > 0) & (D.cap == k)).sum() for k in cap) / len(cap))]}
    for ten, kieu in (("macro_f1", lop), ("do_chinh_xac", "acc")):
        a, b, c = f([(m + "_co", w * r), *dc], kieu), f([(m + "_kh", w * r), *dc], kieu), f(dc, kieu); g, t = a - c, a - b; ra[ten] = {"truoc_khi_xoa": r2(a[0].mean()), "sau_khi_xoa": r2(c[0].mean()), "giam": k17.tom(g), "muc_tang": k17.tom(t, ti), "giam_tru_tang": k17.tom(g - t, ti), "ti_so": r2(g[0].mean() / t[0].mean())}
    ra["dung_o_anh_lien_quan_khi_chua_thay"] = r2(f([(m + "_kh", w * r)], "acc")[0].mean()); ra["dung_o_anh_doi_chung"] = r2(f(dc, "acc")[0].mean()); return ra


def lay(m):
    nd, cum, D, lop, ti = k17.bang(); D = D[D.cap.isin(range(5 if m == "vit" else 10))].reset_index(drop=True); return nd, cum, D, lop, ti, (D.muc != "khong").to_numpy(), D.w.to_numpy(float)


def dc_sach(m):
    nd, cum, D, lop, ti, r, w = lay(m); S = np.load(R / "goi_F" / "do_giong_sscd.npz"); khop = np.zeros(len(D), bool); nhom = D.y.to_numpy(); w2 = w.copy()
    for k in D.cap.unique():
        s = np.flatnonzero(D.cap == k); i = np.searchsorted(S[f"tn3_{k}_vt"], D.vt.to_numpy()[s]); assert (S[f"tn3_{k}_vt"][i] == D.vt.to_numpy()[s]).all(); khop[s] = (S[f"tn3_{k}_train1"][i] >= T) | (S[f"tn3_{k}_train2"][i] >= T); d = s[~r[s]]; giu = d[~khop[d]]; a, b = np.bincount(nhom[d], w[d], 24), np.bincount(nhom[giu], w[giu], 24); w2[d] = 0; w2[giu] = w[giu] * (a / np.maximum(b, 1e-9))[nhom[giu]]; assert (b[a > 0] > 0).all()
    return {"doi_chung_khop_SSCD_%": r2(100 * khop[~r].mean()), **xoa(D, cum, m, lop, ti, r, w2)}


def chac(m):
    nd, cum, D, lop, ti, r, w = lay(m); loai = sorted(nd.loai.unique()); sau = [2 * loai.index(q) + i for q in ("Apple", "Banana", "Orange") for i in (0, 1)]; ch = pd.read_csv(L / "goi_cd" / "cham_cd.csv"); ten = pd.Series(ch.cung_ten.to_numpy(), pd.MultiIndex.from_arrays([ch.cap, ch.vt])).loc[list(zip(D.cap, D.vt))].to_numpy() == 1
    s = np.isin(D.y.to_numpy(), sau) & (ten | ~r); D, r, w = D[s].reset_index(drop=True), r[s], w[s]; return xoa(D, cum, m, np.array(sau), ti, r, w)


def nhan(_):
    nd, cum, D, lop, ti = k17.bang(); r = (D.muc != "khong").to_numpy(); w = D.w.to_numpy(float); y = D.y.to_numpy(); K = D.cap.to_numpy(); vt = D.vt.to_numpy(); P = np.stack([D[m + "_kh"].to_numpy() for m in ("r18", "cnx", "mbv2", "r18b")], 1); sai = (P != y[:, None]).sum(1) * r; kh = pd.read_csv(L / "xem_nhan_khoa.csv"); xem = [pd.read_csv(R / "xem_nhan" / f"xem_nhan_{n}.csv").set_index("ma").loc[kh.ma] for n in ("nguoi_1", "nguoi_2")]
    a, b = xem; loai = sorted(nd.loai.unique()); cot_q = [c for c in a.columns if "loai" in c][0]; chac_ = (a.trang_thai.to_numpy() == b.trang_thai.to_numpy()) & (a[cot_q].to_numpy() == b[cot_q].to_numpy()) & (a.trang_thai.to_numpy() != "KhongChac"); moi = {}
    for i in np.flatnonzero(chac_):
        q, t = a[cot_q].iloc[i], a.trang_thai.iloc[i]
        if q in loai and t in ("Fresh", "Rotten") and (q, t) != (kh.loai[i], kh.nhan[i]):
            moi[int(kh.vt[i])] = 2 * loai.index(q) + (t == "Rotten")

    def tang(yy):
        ra = []
        for k in range(10):
            s = K == k; F = []
            for m in ("r18", "cnx"):
                for ten in ("_co", "_kh"):
                    tp, mau = np.zeros(24), np.zeros(24)
                    for c, h in ((m + ten, w * r), (m + "_1", .5 * w * ~r), (m + "_2", .5 * w * ~r)):
                        p = D[c].to_numpy()[s]; h = h[s]; tp += np.bincount(yy[s], h * (p == yy[s]), 24); mau += np.bincount(yy[s], h, 24) + np.bincount(p, h, 24)
                    F.append(200 * np.mean((tp / np.maximum(mau, 1e-9))[lop]))
            ra.append((F[0] - F[1] + F[2] - F[3]) / 2)
        return float(np.mean(ra))

    y1 = y.copy()
    for v, c in moi.items():
        y1[vt == v] = c
    ung = np.unique(vt[(sai >= 1) & (sai <= 3) & ~np.isin(vt, kh.vt)]); lop_doan = {}
    for v in ung:
        z = P[(vt == v) & r].ravel(); z = z[z != y[vt == v][0]]; lop_doan[v] = np.bincount(z, minlength=24).argmax()
    rng = np.random.default_rng(20270101); ra = {"nhan_sua_theo_hai_nguoi_xem": len(moi), "goc": r2(tang(y)), "sua_anh_da_xem": r2(tang(y1)), "anh_1_den_3_mang_sai_chua_xem": len(ung)}
    for ten, ti_le in (("ti_le_nhu_nhom_da_xem_19_tren_83", 19 / 83), ("ca_anh_chua_ro_37_tren_83", 37 / 83)):
        v_ = []
        for _ in range(int(os.environ.get("DG37_LAP", 100))):
            y2 = y1.copy(); chon = set(ung[rng.random(len(ung)) < ti_le]); g = np.isin(vt, list(chon)); y2[g] = [lop_doan[v] for v in vt[g]]; v_.append(tang(y2))
        ra[ten] = [r2(np.mean(v_)), r2(np.min(v_)), r2(np.max(v_))]
    return ra


def lam(v):
    return globals()[v[0]](v[1])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); V = [("muop_dang", None), ("nhan", None)] + [(t, m) for t in ("dc_sach", "chac") for m in M4]
    with ProcessPoolExecutor(4) as ex:
        kq = dict(zip(V, ex.map(lam, V)))
    ra = {"ghi_chu": "Thăm dò, viết sau khi thấy mọi kết quả. [ước lượng, cận dưới, cận trên 95%], điểm phần trăm.", "muop_dang": kq["muop_dang", None], "nhan": kq["nhan", None], **{t: {m: kq[t, m] for m in M4} for t in ("dc_sach", "chac")}}
    if k17.LAN == 10000:
        (R / "so_lieu_kiem_gop_y_v18.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ra["muop_dang"], ensure_ascii=False)); print(json.dumps(ra["nhan"], ensure_ascii=False))
    for t in ("dc_sach", "chac"):
        for m in M4:
            x = ra[t][m]; print(t, m, {k: v for k, v in x.items() if not isinstance(v, dict)}); [print("   ", z, x[z]) for z in ("macro_f1", "do_chinh_xac")]
