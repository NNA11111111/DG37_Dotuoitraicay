# DG37, goi H - phan tich theo 1_du_lieu/KE_HOACH_GOI_H.md. Viet va thu bang ket qua gia lap TRUOC KHI huan luyen.
# Doc: 3_ket_qua/goi_H/ (giai nen dg37_goi_H.zip), 1_du_lieu/goi_h/, 1_du_lieu/goi_cd/, 3_ket_qua/goi_cd/ (muc tang 15 epoch da co). Ghi 3_ket_qua/goi_H/ket_qua_goi_H.json
# Chay: python -B phan_tich_goi_H.py [thu muc ket qua]      (vai phut)
import hashlib, json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import dg37_goi_cd as cd, dg37_goi_H as gh, phan_tich_goi_cd as pc
from dg37_goi1_phan_tich import gop_cap, p_hai_phia, t_hieu_chinh, tom

O = MA.parents[1]; LAN, HAT, THU = int(os.environ.get("DG37_LAN", 10000)), 61, bool(os.environ.get("DG37_THU"))


def doc(R):
    """{luot: (du doan, metrics)}; chi nhan ket qua cua dung ke hoach, cach chia va ma nguon."""
    ra = {}; mk = hashlib.sha256((O / "1_du_lieu" / "KE_HOACH_GOI_H.md").read_bytes()).hexdigest()[:16]; mc = json.loads((O / "1_du_lieu" / "goi_h" / "tom_tat_h.json").read_text(encoding="utf-8"))["ma_chia_h"]
    for f in sorted(Path(R).glob("H*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8")); h = m["cau_hinh"]; l = (h["phan"], h["bo"], h["lan"], h["mang"], h["train"]); assert f.parent.name == gh.ten_luot(*l)
        assert THU or (h["ma_ke_hoach"] == mk and h["ma_chia_h"] == mc and h["ma_nguon"] == cd.ma_tep(MA / "dg37_goi_H.py") and h["epochs"] == (45 if l[0] == "H2" else 15)), f"{f.parent.name}: thuộc kế hoạch, cách chia hoặc mã khác"
        ra[l] = dict(np.load(f.parent / "du_doan.npz")), m
    return ra, mk


def rut_cum(cum, rng, s, dau):
    C = cum.max() + 1; W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
    if dau:
        W[0] = 1
    return W[:, cum].T                                                      # (anh, lan rut)


def do(Mt, Wk, K, L):
    """Macro-F1 tren cac lop L, va do chinh xac (%), cho tung lan rut."""
    T = (Mt.T @ Wk).T; return pc.macro(T, L), 100 * T[:, :K].sum(1) / np.maximum(T[:, 2 * K:].sum(1), 1e-12)


def loi(Mt, Wk, K):
    T = (Mt.T @ Wk).T; return T[:, 2 * K:].sum(1) - T[:, :K].sum(1)


def phan_h1(D, nd, H, cum, cham, bo):
    te_tep = H[f"{bo}__goc_test_tep"]; te = np.unique(te_tep); so_tep = np.bincount(te_tep, minlength=len(nd))[te].astype(float); trung = np.isin(te, H[f"{bo}__goc_train_tep"]); y_, K = gh.nhan(nd, H, ("H1", bo, 0, "", "")); y = y_[te]; n24 = cd.nhan_lop(nd, 24); hong = np.array(sorted(set(n24[H[f"{bo}__goc_train_tep"]]))) % 2
    q = cham[cham.bo == bo]; L = np.array(sorted(set(y_[q.vt]))); al = np.arange(len(te)); B, dem = {}, {}; _, cm = np.unique(cum[te], return_inverse=True); rng = np.random.default_rng(HAT + ord(bo)); MANG, DOI = gh.MANG, range(gh.SO_DOI)
    for r in DOI:
        g = q[q.lan == r]; j = np.searchsorted(te, g.vt.values); assert np.array_equal(te[j], g.vt.values); w = g.trong_so.values.astype(float); T = g.muc.values == "T"
        for m in MANG:
            for t in ("1", "2", "goc"):
                assert np.array_equal(D["H1", bo, r, m, t][0]["anh"], te)
            p1, p2, pg = (D["H1", bo, r, m, t][0]["doan"].astype(int) for t in ("1", "2", "goc")); co, kh = np.where(T, p1[j], p2[j]), np.where(T, p2[j], p1[j]); y2 = hong[y]
            for ten, p in (("co", co), ("khong", kh), ("goc_cham", pg[j])):
                B[ten, m, r] = pc.bang(y, [(j, p, w)], K); B[ten + "|do_tuoi", m, r] = pc.bang(y2, [(j, hong[p], w)], 2)
                for k in ("byte", "ten"):
                    s = g.kieu.values == k
                    if s.any():
                        B[f"{ten}|{k}", m, r] = pc.bang(y, [(j[s], p[s], np.ones(s.sum()))], K)
            B["goc_tep", m, r] = pc.bang(y, [(al, pg, so_tep)], K); B["goc_tep|do_tuoi", m, r] = pc.bang(y2, [(al, hong[pg], so_tep)], 2)
            if trung.any():
                B["goc_xoa", m, r] = pc.bang(y, [(al[~trung], pg[~trung], so_tep[~trung])], K)
        dem = {k: int((g.kieu == k).sum()) for k in ("byte", "ten", "may_do")}
    F, E = {}, {}
    for a0 in range(0, LAN + 1, 1000):
        s = min(1000, LAN + 1 - a0); W = rut_cum(cm, rng, s, a0 == 0)
        for (t, m, r), M in B.items():
            k2 = t.endswith("|do_tuoi"); f, c = do(M, W, 2 if k2 else K, np.arange(2) if k2 else L); F.setdefault(t, np.zeros((LAN + 1, len(DOI), len(MANG), 2), np.float32))[a0:a0 + s, r, MANG.index(m)] = np.stack([f, c], 1)
            if t.split("|")[0] in ("co", "khong") and not k2:
                E.setdefault(t, np.zeros((LAN + 1, len(DOI), len(MANG))))[a0:a0 + s, r, MANG.index(m)] = loi(M, W, K)
    rut = lambda v: gop_cap(v, HAT)                                          # rut lai nam lan chia doi (hat giong), chung cho moi dai luong

    def bao(X):
        """X (lan, chia doi, mang) -> tung mang va trung binh hai mang."""
        v = rut(X); ra = {m: {"uoc": tom(v[:, i]), "tung_lan": [round(float(z), 3) for z in X[0, :, i]]} for i, m in enumerate(MANG)}; ra["TB2"] = {"uoc": tom(v.mean(1)), "p": round(p_hai_phia(v.mean(1)), 4), "tung_lan": [round(float(z), 3) for z in X[0].mean(1)]}; return ra
    d = lambda a, b, i: bao(F[a][..., i] - F[b][..., i]); diem = lambda t: {m: [round(float(z), 3) for z in F[t][0, :, i].mean(0)] for i, m in enumerate(MANG)}
    ra = {"so_lop_hoc": K, "so_lop_cham": len(L), "anh_cham": len(g), "kieu_lien_ket": dem, "tep_test": len(te_tep), "tep_test_trung_byte_%": round(100 * float((so_tep * trung).sum() / so_tep.sum()), 1), "diem_[macro_f1,do_chinh_xac]": {t: diem(t) for t in F if t.split("|")[-1] not in ("byte", "ten") and t != "goc_xoa"}, "do_chinh_xac_[ResNet18,MobileNetV2]": {t: [v[1] for v in diem(t).values()] for t in F if t.split("|")[-1] in ("byte", "ten") or t == "goc_xoa"}, "DELTA_macro_f1": d("co", "khong", 0), "DELTA_do_chinh_xac": d("co", "khong", 1), "DELTA_gop_ve_tuoi_hong_macro_f1": d("co|do_tuoi", "khong|do_tuoi", 0),
          "DELTA_do_chinh_xac_theo_kieu": {k: d(f"co|{k}", f"khong|{k}", 1) for k in ("byte", "ten") if f"co|{k}" in F}, "tong_do_lech_macro_f1": d("goc_tep", "khong", 0), "tong_do_lech_do_chinh_xac": d("goc_tep", "khong", 1), "dem_lap_va_thanh_phan_macro_f1": d("goc_tep", "goc_cham", 0), "goc_cham_tru_khong_macro_f1": d("goc_cham", "khong", 0)}
    ra["loi_mat_di_%"] = {t: {**{m: tom(100 * (1 - rut(E[a])[:, i] / np.maximum(rut(E[b])[:, i], 1e-9))) for i, m in enumerate(MANG)}, "TB2": tom(100 * (1 - rut(E[a]).sum(1) / np.maximum(rut(E[b]).sum(1), 1e-9))), "so_loi_[co,khong]": [int(E[a][0].sum()), int(E[b][0].sum())]} for t, a, b in (("chung", "co", "khong"), ("byte", "co|byte", "khong|byte"), ("ten", "co|ten", "khong|ten")) if a in E}
    if trung.any():
        giam = F["goc_tep"][..., 1] - F["goc_xoa"][..., 1]; D_ = F["co"][..., 1] - F["khong"][..., 1]; ra["xoa_trung_byte_khoi_test"] = {"tep_con_lai": int(so_tep[~trung].sum()), "giam_do_chinh_xac": bao(giam), "giam_tru_DELTA": bao(giam - D_)}; v = ra["xoa_trung_byte_khoi_test"]["giam_tru_DELTA"]["TB2"]["uoc"]
        ra["xoa_trung_byte_khoi_test"]["ket_luan"] = "xóa cho điểm giảm ít hơn mức tăng thật" if v[2] < 0 else "xóa cho điểm giảm nhiều hơn mức tăng thật" if v[1] > 0 else "xóa cho số gần mức tăng, chưa phân biệt được"
    v = ra["DELTA_macro_f1"]["TB2"]["uoc"]; ra["ket_luan"] = "ảnh họ hàng nâng điểm trên cách chia gốc" if v[1] > 0 else "chưa thấy mức tăng trên cách chia gốc"; return ra


def phan_h2(D, nd, Z3, cham3, R15):
    y24 = cd.nhan_lop(nd, 24); cum = Z3["cum"]; CAP = range(gh.SO_CAP); L = np.array(sorted(set.intersection(*[set(y24[cham3.vt[cham3.cap == k]]) for k in CAP]))); _, cm = np.unique(cum, return_inverse=True); B, lich = {}, {"epoch_tot_nhat": [], "val": []}; rng = np.random.default_rng(53); E = len(next(v for l, v in D.items() if l[0] == "H2")[0]["doan_epoch"])
    P15 = {(k, b): np.load(R15 / f"cap{k:02d}__r18_24_tc__train{b}" / "du_doan.npz")["doan"].astype(int)[np.searchsorted(Z3[f"{k:02d}__test"], np.sort(cham3.vt.values[cham3.cap == k]))] for k in CAP for b in (1, 2)}; q = {k: cham3[cham3.cap == k].sort_values("vt") for k in CAP}
    for k in CAP:
        g = q[k]; X = [D["H2", "TN3", k, "ResNet18", t][0] for t in ("1", "2")]; assert all(np.array_equal(x["anh"], g.vt.values) for x in X); m = g.muc.values; w = g.trong_so.values.astype(float); y = y24[g.vt.values]; al = np.arange(len(g)); dc, lq = al[m == "khong"], al[m != "khong"]; e = [int(np.argmax(x["val"])) for x in X]; lich["epoch_tot_nhat"].append([z + 1 for z in e]); lich["val"].append([round(float(x["val"][z]), 3) for x, z in zip(X, e)]); mot = np.ones(len(g))
        for t, (a, b) in {"tot_nhat": [x["doan_epoch"][z].astype(int) for x, z in zip(X, e)], "cuoi": [x["doan_epoch"][-1].astype(int) for x in X], "15_epoch_cu": [P15[k, 1], P15[k, 2]], **{f"ep{i + 1}": [x["doan_epoch"][i].astype(int) for x in X] for i in range(E)}}.items():
            co, kh = np.where(m == "T", a, b), np.where(m == "T", b, a); d_ = [(dc, a[dc], .5 * mot[dc]), (dc, b[dc], .5 * mot[dc])]; B[t, k] = [pc.bang(y, [(lq, p[lq], w[lq]), *d_], 24) for p in (co, kh)] + [pc.bang(y, [(lq, p[lq], mot[lq])], 24) for p in (co, kh)]
    TEN = list(dict.fromkeys(t for t, _ in B)); chinh = ("tot_nhat", "cuoi", "15_epoch_cu"); F = {t: np.zeros(((LAN if t in chinh else 0) + 1, len(CAP), 2)) for t in TEN}; X = {t: np.zeros_like(F[t]) for t in TEN}
    for a0 in range(0, LAN + 1, 1000):
        s = min(1000, LAN + 1 - a0); C = cm.max() + 1; W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for i, k in enumerate(CAP):
            Wk = W[:, cm[q[k].vt.values]].T
            for t in TEN:
                n = s if t in chinh else 1
                if t in chinh or a0 == 0:
                    M = B[t, k]; F[t][a0:a0 + n, i] = np.stack([do(M[z], Wk[:, :n], 24, L)[0] for z in (0, 1)], 1); X[t][a0:a0 + n, i] = np.stack([loi(M[z], Wk[:, :n], 24) for z in (2, 3)], 1)
    ti = float(np.mean([len(Z3[f"{k:02d}__test"]) / len(Z3[f"{k:02d}__1"]) for k in CAP])); rut = lambda v: gop_cap(v[:, :, None], 54)[:, 0]
    gon = lambda d: {"chenh": tom(rut(d)), "p": round(p_hai_phia(rut(d)), 4), "t_hieu_chinh": t_hieu_chinh(d[0], ti), "tung_cap": [round(float(z), 3) for z in d[0]]}; tang = {t: F[t][..., 0] - F[t][..., 1] for t in TEN}; mat = lambda t: tom(100 * (1 - rut(X[t][..., 0]) / np.maximum(rut(X[t][..., 1]), 1e-9)))
    ra = {"so_epoch": E, "so_lop_tinh_f1": len(L), **lich, **{t: {"diem_co_khong": [round(float(z), 3) for z in F[t][0].mean(0)], "muc_tang": gon(tang[t]), "loi_mat_di_%": mat(t)} for t in chinh}, "tot_nhat_tru_15_epoch": {"muc_tang": gon(tang["tot_nhat"] - tang["15_epoch_cu"]), "diem_khong_co_ho_hang": gon(F["tot_nhat"][..., 1] - F["15_epoch_cu"][..., 1]), "diem_co_ho_hang": gon(F["tot_nhat"][..., 0] - F["15_epoch_cu"][..., 0])}}
    ra["theo_epoch_[co,khong,muc_tang,loi_mat_di_%]"] = {i + 1: [round(float(z), 3) for z in (*F[f"ep{i + 1}"][0].mean(0), tang[f"ep{i + 1}"][0].mean(), 100 * (1 - X[f"ep{i + 1}"][0, :, 0].sum() / max(X[f"ep{i + 1}"][0, :, 1].sum(), 1e-9)))] for i in range(E)}
    v, t, h = ra["tot_nhat"]["muc_tang"]["chenh"], ra["tot_nhat"]["muc_tang"]["t_hieu_chinh"], ra["tot_nhat_tru_15_epoch"]["muc_tang"]["t_hieu_chinh"]; ra["ket_luan"] = ("mức tăng vẫn còn khi học lâu hơn" + ("" if t[1] > 0 else ", nhưng chưa chắc")) if v[1] > 0 else "không còn thấy mức tăng khi học lâu hơn"; ra["ket_luan_so_15_epoch"] = "nhỏ đi" if h[2] < 0 else "lớn lên" if h[1] > 0 else "chưa thấy khác"; return ra


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "3_ket_qua" / "goi_H"; D, mk = doc(R); nd, _, Z3, cham3, _ = pc.nap(); H = dict(np.load(O / "1_du_lieu" / "goi_h" / "chia_h.npz")); cham = pd.read_csv(O / "1_du_lieu" / "goi_h" / "cham_h.csv"); ra = {"ghi_chu": "Theo kế hoạch gói H. [ước lượng, cận dưới, cận trên 95%], điểm phần trăm.", "ma_ke_hoach": mk, "so_luot": len(D), "phan_du": []}
    du = lambda p, b=None: all(l in D for l in gh.ds_luot(gh.SO_DOI, gh.SO_CAP) if l[0] == p and b in (None, l[1]))
    for b in ("B", "A"):
        if du("H1", b):
            ra["phan_du"].append(f"H1|{b}"); ra[f"H1_bo_{b}"] = phan_h1(D, nd, H, Z3["cum"], cham, b)
    if du("H2"):
        ra["phan_du"].append("H2"); ra["H2"] = phan_h2(D, nd, Z3, cham3, O / "3_ket_qua" / "goi_cd")
    if len(ra["phan_du"]) < 3:
        print("CHƯA ĐỦ LƯỢT: mới phân tích được", ra["phan_du"])
    (R / "ket_qua_goi_H.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({k: v for k, v in ra.items()}, ensure_ascii=False)[:6000])
