# DG37, Goi 1 - phan tich ket qua. Ma nay viet va thu bang du lieu gia lap TRUOC KHI huan luyen (xem 1_du_lieu/KE_HOACH_PHAN_TICH_GOI1.md).
# Doc: thu muc du lieu cua notebook 3 (anh.csv, chia.npz, cham.csv) va thu muc ket qua cua notebook 4 (moi luot mot thu muc co du_doan.npy).
# Chay tren may: python dg37_goi1_phan_tich.py <thu muc du lieu> <thu muc ket qua>
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CH4 = ("DINOv2 frozen", "DINOv2 finetune", "ResNet18 frozen", "ResNet18 finetune")   # bon cau hinh cu: so chinh
CH5 = CH4 + ("ResNet18 toan_mang",)
CHA = ("DINOv2 frozen", "ResNet18 finetune", "ResNet18 toan_mang")
BEN_ABC, BEN_A = ("ro", "sach"), ("ban_sao", "khac_anh", "xa_gio")
B, HAT, BIEN = 10000, 37, 0.5    # so lan rut lai, hat giong, bien tuong duong (diem %) cho nhom doi chung


def f1(T):
    """T (..., 6): (dung 0, doan 0, that 0, dung 1, doan 1, that 1) -> Macro-F1 (%)."""
    T = np.asarray(T, float)
    return 50 * (2 * T[..., 0] / np.maximum(T[..., 1] + T[..., 2], 1e-12) + 2 * T[..., 3] / np.maximum(T[..., 4] + T[..., 5], 1e-12))


def bang_dem(y, X, w):
    """y (n,), X (n, luot), w (n,) -> (n, luot, 6)."""
    o = []
    for k in (0, 1):
        a, b = (y == k).astype(np.float32)[:, None], (X == k).astype(np.float32)
        o += [a * b, b, np.repeat(a, X.shape[1], 1)]
    return np.stack(o, 2) * w[:, None, None].astype(np.float32)


def tom(v, muc=95):
    a = (100 - muc) / 2
    return [round(float(x), 4) for x in (v[0], np.percentile(v[1:], a), np.percentile(v[1:], 100 - a))]


def p_hai_phia(v):
    d = v[1:]; return float(min(1, 2 * min((1 + (d <= 0).sum()) / (len(d) + 1), (1 + (d >= 0).sum()) / (len(d) + 1))))


def rut_abc(cham, cap, y, X, nhom, lan=B, hat=HAT):
    """X[cap][ben] (anh dem cham cua cap, cau hinh). Tra ve {nhom: H (lan + 1, so cap, cau hinh)}: ro tru sach, tung lan rut lai cum.
    Cac cum duoc rut chung cho ca 10 cap, vi cung mot cum co the duoc cham o nhieu cap."""
    rng = np.random.default_rng(hat); ten, ma = np.unique(cham.cum.values, return_inverse=True); C = len(ten)
    ra = {t: np.zeros((lan + 1, len(cap), X[cap[0]]["ro"].shape[1]), np.float32) for t in nhom}; muc = {t: {b: np.zeros((len(cap), X[cap[0]]["ro"].shape[1])) for b in BEN_ABC} for t in nhom}
    M = {}
    for j, k in enumerate(cap):
        i = np.flatnonzero(cham.cap.values == k); q = cham.iloc[i]
        for t, chon in nhom.items():
            w = chon(q).astype(float)
            M[j, t] = ma[i], {b: bang_dem(y[i], X[k][b], w).reshape(len(i), -1) for b in BEN_ABC}
    for a in range(0, lan + 1, 500):
        n = min(500, lan + 1 - a); W = rng.multinomial(C, np.full(C, 1 / C), size=n).astype(np.float32)
        if a == 0:
            W[0] = 1
        for (j, t), (m, D) in M.items():
            f = {b: f1((W[:, m] @ D[b]).reshape(n, -1, 6)) for b in BEN_ABC}
            ra[t][a:a + n, j] = f["ro"] - f["sach"]
            if a == 0:
                for b in BEN_ABC:
                    muc[t][b][j] = f[b][0]
    return ra, muc


def gop_cap(H, hat=HAT + 1):
    """Rut lai ca cac cap chia. H (lan + 1, cap, cau hinh) -> (lan + 1, cau hinh)."""
    n = H.shape[1]; W = np.random.default_rng(hat).multinomial(n, np.full(n, 1 / n), size=H.shape[0]) / n; W[0] = 1 / n
    return np.einsum("bk,bkc->bc", W, H)


def t_hieu_chinh(d, ti_le):
    """Khoang t co hieu chinh Nadeau-Bengio cho cac lan chia trung nhau mot phan. d: moi cap mot so. ti_le = so test / so train."""
    n = len(d); s = np.sqrt((1 / n + ti_le) * d.var(ddof=1)); h = stats.t.ppf(0.975, n - 1) * s
    return [round(float(v), 4) for v in (d.mean(), d.mean() - h, d.mean() + h)]


NHOM = {"chung": lambda q: q.trong_so.values, "lien_quan": lambda q: (q.muc != "khong").values, "doi_chung": lambda q: (q.muc == "khong").values, "khong_trong_so": lambda q: np.ones(len(q)),
        "cung_anh_goc": lambda q: (q.muc == "cung_anh_goc").values, "gan_giong": lambda q: (q.muc == "gan_giong").values}


def phan_tich_abc(cham, y, X, ti_le=0.25, lan=B):
    """cham: bang anh dem cham nhom abc (cap, cum, muc, trong_so). y: nhan. X[cap][ben]: du doan 0/1 theo CH5."""
    cap = sorted(X); H, muc = rut_abc(cham, cap, y, X, NHOM, lan); G = {t: gop_cap(h) for t, h in H.items()}
    ra = {"so_cap": len(cap), "nhom": {}}
    for t in NHOM:
        g = G[t]; r = {c: {"ro": round(float(muc[t]["ro"][:, i].mean()), 4), "sach": round(float(muc[t]["sach"][:, i].mean()), 4), "chenh": tom(g[:, i]), "khoang_90": tom(g[:, i], 90), "t_hieu_chinh": t_hieu_chinh(H[t][0, :, i], ti_le), "tung_cap": [round(float(v), 3) for v in H[t][0, :, i]]} for i, c in enumerate(CH5)}
        m = g[:, :4].mean(1); r["TB4"] = {"chenh": tom(m), "khoang_90": tom(m, 90), "t_hieu_chinh": t_hieu_chinh(H[t][0, :, :4].mean(1), ti_le), "tung_cap": [round(float(v), 3) for v in H[t][0, :, :4].mean(1)]}
        ra["nhom"][t] = r
    ra["lien_quan_tru_doi_chung"] = {**{c: tom((G["lien_quan"] - G["doi_chung"])[:, i]) for i, c in enumerate(CH5)}, "TB4": tom((G["lien_quan"] - G["doi_chung"])[:, :4].mean(1))}
    h1, h2, h3 = G["chung"][:, :4].mean(1), G["chung"][:, 4], G["chung"][:, 4] - G["chung"][:, 3]
    ra["gia_thuyet"], tiep = [], True
    for t, v in (("H1: trung bình bốn cấu hình cũ khác 0", h1), ("H2: ResNet18 học toàn mạng khác 0", h2), ("H3: ResNet18 toàn mạng khác ResNet18 chỉ mở khối cuối", h3)):
        p = p_hai_phia(v); dat = tiep and p < 0.05; ra["gia_thuyet"].append({"ten": t, "chenh": tom(v), "p": round(p, 4), "ket_luan": "bác bỏ giả thuyết không" if dat else "chưa kết luận" if tiep else "không xét, vì giả thuyết trước chưa đạt"}); tiep = dat
    k = ra["nhom"]["doi_chung"]["TB4"]["khoang_90"]; ra["doi_chung_tuong_duong"] = {"bien": BIEN, "khoang_90": k, "dat": bool(-BIEN < k[1] and k[2] < BIEN)}
    return ra


def phan_tich_A(cham, y, X, lan=B):
    """Gop 10 phan: moi anh chup cua bo A duoc cham dung mot lan. Rut lai phan chia, roi khoi 5 anh chup lien tiep trong phan."""
    rng = np.random.default_rng(HAT + 2); cap = sorted(X); c = cham.reset_index(drop=True)
    khoi, ma = np.unique(c.khoi.values, return_inverse=True); phan_khoi = pd.Series(c.cap.values).groupby(ma).first().values
    Z = np.zeros((len(c), len(BEN_A), len(CHA)), int)
    for k in cap:
        i = np.flatnonzero(c.cap.values == k)
        for j, b in enumerate(BEN_A):
            Z[i, j] = X[k][b]
    D = np.zeros((len(khoi), len(BEN_A) * len(CHA) * 6), np.float32); np.add.at(D, ma, bang_dem(y, Z.reshape(len(c), -1), np.ones(len(c))).reshape(len(c), -1))
    W = np.zeros((lan + 1, len(khoi)), np.float32); W[0] = 1; tt = [np.flatnonzero(phan_khoi == k) for k in cap]
    Wp = rng.multinomial(len(cap), np.full(len(cap), 1 / len(cap)), size=lan)
    for j, i in enumerate(tt):
        W[1:, i] = rng.multinomial(len(i), np.full(len(i), 1 / len(i)), size=lan) * Wp[:, [j]]
    F = f1((W @ D).reshape(lan + 1, len(BEN_A), len(CHA), 6)); ra = {"so_phan": len(cap), "anh_chup": len(c), "khoi": len(khoi), "diem": {b: {x: round(float(F[0, j, i]), 4) for i, x in enumerate(CHA)} for j, b in enumerate(BEN_A)}}
    for ten, a, b in (("ban_sao_tru_khac_anh", 0, 1), ("khac_anh_tru_xa_gio", 1, 2), ("ban_sao_tru_xa_gio", 0, 2)):
        h = F[:, a] - F[:, b]; ra[ten] = {**{x: tom(h[:, i]) for i, x in enumerate(CHA)}, "TB3": tom(h.mean(1))}
    return ra


def doc_ket_qua(DL, KQ):
    """Doc du doan cua cac luot da xong. Chi dung cap (phan) co du moi luot."""
    DL, KQ = Path(DL), Path(KQ); nd = pd.read_csv(DL / "anh.csv", dtype=str); cham = pd.read_csv(DL / "cham.csv", dtype={"muc": str, "khoi": str, "sha256": str}, keep_default_na=False)
    cham["trong_so"] = cham.trong_so.astype(float); cham["cum"] = nd.cum.values[cham.vt]; y = (nd.nhan == "Rotten").astype(int).values
    vt = np.load(KQ / "thu_tu_anh.npy"); noi = np.full(len(nd), -1); noi[vt] = np.arange(len(vt)); cham = cham[noi[cham.vt] >= 0].reset_index(drop=True)
    P = {}
    for f in KQ.glob("*/metrics.json"):
        h = json.loads(f.read_text(encoding="utf-8"))["cau_hinh"]; P[h["nhom"], h["cap"], h["ben"], f"{h['mang']} {h['kieu']}"] = (np.load(f.parent / "du_doan.npy") > 0.5).astype(int)
    ra = {}
    for nhom, BEN, CH in (("abc", BEN_ABC, CH5), ("A", BEN_A, CHA)):
        cap = [k for k in sorted(set(cham.cap[cham.nhom == nhom])) if all((nhom, k, b, c) in P for b in BEN for c in CH)]
        q = cham[(cham.nhom == nhom) & cham.cap.isin(cap)].reset_index(drop=True)
        ra[nhom] = q, y[q.vt.values], {k: {b: np.stack([P[nhom, k, b, c][noi[q.vt.values[q.cap.values == k]]] for c in CH], 1) for b in BEN} for k in cap}
    return nd, y, noi, P, ra


def diem_thuong(nd, y, noi, P, DL, cap):
    """Diem 'thuong bao cao': model ro, moi anh test ngau nhien mot lan, roi moi cum mot anh. Chi mo ta, khong kem khoang tin cay."""
    T = np.load(Path(DL) / "chia.npz"); ra = {c: [] for c in CH5}
    for k in cap:
        v = T[f"test__{k:02d}"]; v = v[noi[v] >= 0]; mot = ~pd.Series(nd.cum.values[v]).duplicated().values
        for c in CH5:
            x = P["abc", k, "ro", c][noi[v]][:, None]; D = bang_dem(y[v], x, np.ones(len(v)))
            ra[c].append([float(f1(D.sum(0))[0]), float(f1(D[mot].sum(0))[0])])
    return {c: [round(float(z), 4) for z in np.mean(v, 0)] for c, v in ra.items()}


def chay(DL, KQ, ghi=True, lan=B):
    nd, y, noi, P, R = doc_ket_qua(DL, KQ); ra = {}
    tt = json.loads((Path(DL) / "tom_tat_goi1.json").read_text(encoding="utf-8")); ra["ma_goi"] = tt["ma_goi"]
    q, yy, X = R["abc"]
    if X:
        t = tt["chia"]["abc"]; ti = float(np.mean([v["cum_test_ngau_nhien"] / v["cum_train_sach"] for v in t])); ra["abc"] = {"ti_le_test_train": round(ti, 4), **phan_tich_abc(q, yy, X, ti, lan)}; ra["abc"]["diem_thuong"] = diem_thuong(nd, y, noi, P, DL, sorted(X))
    q, yy, X = R["A"]
    if X:
        ra["A"] = phan_tich_A(q, yy, X, lan)
    f = Path(KQ) / "lang_gieng.csv"
    if f.is_file():                                              # lang gieng gan nhat: khong hoc, chi nho
        g = pd.read_csv(f); g["dung"] = y[g.vt] == y[g.vt_gan_nhat]; g = g.merge(pd.read_csv(Path(DL) / "cham.csv", keep_default_na=False)[["nhom", "cap", "vt", "muc", "trong_so"]], on=["nhom", "cap", "vt"], validate="m:1")
        g["lq"] = np.where(g.muc == "khong", "doi_chung", np.where(g.muc == "A", "A", "lien_quan")); m = []
        for (n, l, b), v in g.groupby(["nhom", "lq", "ben"]):
            z = [float(f1(bang_dem(y[u.vt.values], y[u.vt_gan_nhat.values][:, None], np.ones(len(u))).sum(0))[0]) for _, u in v.groupby("cap")]; m.append({"nhom": n, "anh": l, "ben": b, "macro_f1": round(float(np.mean(z)), 4), "cos_trung_vi": round(float(v.cos.median()), 4)})
        ra["lang_gieng"] = m
    if ghi:
        (Path(KQ) / "ket_qua_goi1.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    return ra


def in_ra(ra):
    v = lambda t: f"{t[0]:+.2f} ({t[1]:.2f} đến {t[2]:.2f})"
    if "abc" in ra:
        a = ra["abc"]; print(f"\nPHẦN 1. Hợp A + B + C, {a['so_cap']} cặp chia. Chênh lệch Macro-F1 (rò trừ sạch), điểm %, khoảng 95%:")
        print(pd.DataFrame({t: {c: v(x["chenh"]) for c, x in a["nhom"][k].items()} for t, k in (("mọi cụm test (có trọng số)", "chung"), ("ảnh có ảnh liên quan", "lien_quan"), ("đối chứng", "doi_chung"))}).to_string())
        for g in a["gia_thuyet"]:
            print(f"  {g['ten']}: {v(g['chenh'])}, p = {g['p']}: {g['ket_luan']}")
        print(f"  Đối chứng nằm gọn trong ±{BIEN} điểm (khoảng 90%):", "có" if a["doi_chung_tuong_duong"]["dat"] else "chưa")
    if "A" in ra:
        a = ra["A"]; print(f"\nPHẦN 2. Riêng bộ A, {a['anh_chup']} ảnh chụp, {a['so_phan']} phần:"); print(pd.DataFrame(a["diem"]).round(2).to_string())
        print(pd.DataFrame({t: {c: v(x) for c, x in a[k].items()} for t, k in (("có bản sao − khác ảnh", "ban_sao_tru_khac_anh"), ("khác ảnh − xa giờ", "khac_anh_tru_xa_gio"))}).to_string())


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); in_ra(chay(sys.argv[1], sys.argv[2]))
