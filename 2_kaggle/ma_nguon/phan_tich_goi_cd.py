# DG37, goi C+D - phan tich theo 1_du_lieu/KE_HOACH_GOI_CD.md. Viet va thu bang du doan gia lap TRUOC KHI huan luyen.
# Doc: 3_ket_qua/notebook_3/anh.csv, 1_du_lieu/goi_cd/, 3_ket_qua/goi_cd/ (giai nen dg37_goi_cd.zip). Ghi 3_ket_qua/goi_cd/ket_qua_goi_cd.json
# Chay: python -B phan_tich_goi_cd.py [thu muc ket qua]      (duoi hai phut)
import hashlib, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import dg37_goi_cd as cd
from dg37_goi1_phan_tich import gop_cap, p_hai_phia, t_hieu_chinh, tom

O = MA.parents[1]; CH = ("r18_2_tho", "r18_2_tc", "r18_24_tc", "cnx_24_tc"); LAN, HAT = 10000, 53


def doc(R):
    """P[cap, cau hinh, train] = lop du doan cho moi anh test cua cap do. Chi dung cap co du 8 luot."""
    P, cau = {}, []
    for f in sorted(Path(R).glob("cap*/metrics.json")):
        h = json.loads(f.read_text(encoding="utf-8"))["cau_hinh"]; P[h["cap"], h["cau_hinh"], h["train"]] = np.load(f.parent / "du_doan.npz")["doan"].astype(int); cau.append(h)
    cap = [k for k in range(cd.SO_CAP) if all((k, c, b) in P for c in CH for b in cd.BEN)]; return P, cap, cau


def macro(T, K):
    """T (..., 3K): (dung, doan, that) theo lop -> Macro-F1 (%) tren cac lop K."""
    T = T.reshape(*T.shape[:-1], 3, -1)[..., K]; return 100 * np.mean(2 * T[..., 0, :] / np.maximum(T[..., 1, :] + T[..., 2, :], 1e-12), -1)


def bang(y, phan, C):
    """phan: danh sach (vi tri hang, du doan, trong so). Tra ve ma tran thua (so hang, 3C)."""
    h, c, v = [], [], []
    for i, d, w in phan:
        dung = d == y[i]; h += [i[dung], i, i]; c += [y[i][dung], C + d, 2 * C + y[i]]; v += [w[dung], w, w]
    return sparse.csr_matrix((np.concatenate(v), (np.concatenate(h), np.concatenate(c))), shape=(len(y), 3 * C))


def tinh(nd, cum, Z, cham, P, cap, lan=LAN):
    n2, n24 = cd.nhan_lop(nd, 2), cd.nhan_lop(nd, 24); _, ma = np.unique(cum, return_inverse=True); C_ = ma.max() + 1; rng = np.random.default_rng(HAT); q = {k: cham[cham.cap == k].reset_index(drop=True) for k in cap}; VT = {k: {v: i for i, v in enumerate(Z[f"{k:02d}__test"].tolist())} for k in cap}
    lop24 = sorted(set.intersection(*[set(n24[g.vt]) for g in q.values()])); B, KL = {}, {}                       # chi tinh lop co anh cham o moi cap
    for k in cap:
        g = q[k]; j = np.array([VT[k][v] for v in g.vt]); m = g.muc.values; w = g.trong_so.values; al = np.arange(len(g)); T, X, dc = (al[m == t] for t in ("T", "X", "khong")); lq = np.r_[T, X]
        for c in CH:
            K = cd.CAU_HINH[c][1]; p1, p2 = P[k, c, 1][j], P[k, c, 2][j]
            for t, y, a, b, s in ((c, (n2 if K == 2 else n24)[g.vt.values], p1, p2, K), *([(c + "|do_tuoi", n2[g.vt.values], p1 % 2, p2 % 2, 2)] if K == 24 else [])):
                KL[t] = np.arange(2) if s == 2 else np.array(lop24); d_, h_ = np.where(m == "T", a, b), np.where(m == "T", b, a); W1 = np.ones(len(g)); doi = [(dc, a[dc], .5 * W1[dc]), (dc, b[dc], .5 * W1[dc])]
                def them(ten, co, khong):
                    B[ten, t, k] = (bang(y, co, s), bang(y, khong, s))
                them("chinh", [(lq, d_[lq], w[lq]), *doi], [(lq, h_[lq], w[lq]), *doi]); them("lien_quan", [(lq, d_[lq], W1[lq])], [(lq, h_[lq], W1[lq])])
                if "|" not in t:
                    them("doi_chung_train1_tru_train2", [(dc, a[dc], W1[dc])], [(dc, b[dc], W1[dc])])
                    them("mot_chieu_T", [(T, a[T], 2 * w[T]), (dc, a[dc], W1[dc])], [(T, b[T], 2 * w[T]), (dc, b[dc], W1[dc])]); them("mot_chieu_X", [(X, b[X], 2 * w[X]), (dc, b[dc], W1[dc])], [(X, a[X], 2 * w[X]), (dc, a[dc], W1[dc])])
                    for ten, giu in (("bo_nghi_ma_bam", g.con_nghi_ma_bam.values == 0), ("chi_cung_ten", (g.cung_ten.values == 1) | (m == "khong"))):
                        L, D = lq[giu[lq]], dc[giu[dc]]; dd = [(D, a[D], .5 * W1[D]), (D, b[D], .5 * W1[D])]; them(ten, [(L, d_[L], w[L]), *dd], [(L, h_[L], w[L]), *dd])
    khoa = sorted({(a, b) for a, b, _ in B}); H = {(a, b): np.zeros((lan + 1, len(cap), 2), np.float32) for a, b in khoa}
    LOI = {c: np.zeros((lan + 1, len(cap), 3)) for c in CH}                      # loi khi da thay, loi khi chua thay, so anh lien quan
    for a0 in range(0, lan + 1, 1000):
        s = min(1000, lan + 1 - a0); W = np.bincount((rng.integers(0, C_, (s, C_)) + np.arange(s)[:, None] * C_).ravel(), minlength=s * C_).reshape(s, C_).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for j, k in enumerate(cap):
            Wk = W[:, ma[q[k].vt.values]].T
            for a, b in khoa:
                r = [(M.T @ Wk).T for M in B[a, b, k]]; H[a, b][a0:a0 + s, j] = np.stack([macro(x, KL[b]) for x in r], 1)
                if a == "lien_quan" and "|" not in b:
                    L = len(r[0][0]) // 3; LOI[b][a0:a0 + s, j] = np.stack([r[i][:, 2 * L:].sum(1) - r[i][:, :L].sum(1) for i in (0, 1)] + [r[0][:, 2 * L:].sum(1)], 1)
    ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in cap])); hieu = {x: h[..., 0] - h[..., 1] for x, h in H.items()}
    def gon(D):                                                                   # D (lan + 1, cap): mot dai luong theo tung cap chia
        v = gop_cap(D[:, :, None], HAT + 1)[:, 0]; t = t_hieu_chinh(D[0].astype(float), ti); return {"chenh": tom(v), "p": round(p_hai_phia(v), 4), "t_hieu_chinh": t, "tung_cap": [round(float(z), 3) for z in D[0]]}
    ra = {"so_cap": len(cap), "so_lop_tinh_f1": len(lop24), "ti_le_test_train": round(ti, 4), "diem": {f"{a}|{b}": [round(float(z), 3) for z in h[0].mean(0)] for (a, b), h in H.items() if a in ("chinh", "lien_quan")}}
    ra["muc_tang"] = {a: {b: gon(hieu[a, b]) for a2, b in khoa if a2 == a} for a in sorted({a for a, _ in khoa})}
    TB24 = lambda a: (hieu[a, "r18_24_tc"] + hieu[a, "cnx_24_tc"]) / 2
    for a in ra["muc_tang"]:
        ra["muc_tang"][a]["TB24"] = gon(TB24(a))
    ra["gia_thuyet"], tiep = [], True
    for t, D in (("H1: 24 lớp, trung bình hai mạng, khác 0", TB24("chinh")), ("H2: ResNet18, 24 lớp khác 2 lớp", hieu["chinh", "r18_24_tc"] - hieu["chinh", "r18_2_tc"]), ("H3: ResNet18 2 lớp, cách học mới khác cách học cũ", hieu["chinh", "r18_2_tc"] - hieu["chinh", "r18_2_tho"])):
        g = gon(D); dat = tiep and g["p"] < .05; vung = dat and g["t_hieu_chinh"][1] * g["t_hieu_chinh"][2] > 0; ra["gia_thuyet"].append({"ten": t, **g, "ket_luan": "đạt, và khoảng thận trọng cũng không chứa 0" if vung else "đạt, nhưng khoảng thận trọng còn chứa 0" if dat else "chưa kết luận" if tiep else "không xét, vì giả thuyết trước chưa đạt"}); tiep = dat
    ra["mo_ta"] = {"ConvNeXt tru ResNet18, 24 lop": gon(hieu["chinh", "cnx_24_tc"] - hieu["chinh", "r18_24_tc"])}
    w = np.random.default_rng(HAT + 1).multinomial(len(cap), np.full(len(cap), 1 / len(cap)), size=lan + 1); w[0] = 1
    ra["phan_tram_loi_mat_di"] = {}
    for c in CH:
        S = np.einsum("bk,bkc->bc", w, LOI[c]); ra["phan_tram_loi_mat_di"][c] = {"mat_di": tom(100 * (1 - S[:, 0] / np.maximum(S[:, 1], 1e-9))), "loi_khi_da_thay": round(100 * S[0, 0] / S[0, 2], 3), "loi_khi_chua_thay": round(100 * S[0, 1] / S[0, 2], 3)}
    ra["diem_thuong"] = thuong(nd, cum, Z, q, P, cap, KL, {c: H["chinh", c][0, :, 1] for c in CH}); return ra


def thuong(nd, cum, Z, q, P, cap, KL, sach):
    """Diem thuong bao cao: moi anh test mot lan, cham bang model da thay anh lien quan cua no nhu chia ngau nhien (cum bi cat o train 1 thi dung model 2 va nguoc lai; con lai lay nua hai ben). Chi mo ta, khong kem khoang tin cay."""
    ra = {c: [] for c in CH}
    for j, k in enumerate(cap):
        te = Z[f"{k:02d}__test"]; c1, c2 = (set(cum[Z[f"{k:02d}__{b}"]].tolist()) for b in (1, 2)); a, b = (np.array([v in s for v in cum[te].tolist()]) for s in (c1, c2)); al = np.arange(len(te)); h = np.where(a == b, .5, 0.); w1, w2 = np.where(a & ~b, 1., h), np.where(b & ~a, 1., h); le = ~a & ~b
        for c in CH:
            K = cd.CAU_HINH[c][1]; y = cd.nhan_lop(nd, K)[te]; f = lambda g: float(macro(np.asarray(bang(y, [(al[g], P[k, c, 1][g], w1[g]), (al[g], P[k, c, 2][g], w2[g])], K).sum(0)).ravel(), KL[c])); ra[c].append((f(np.ones(len(te), bool)), f(le), float(sach[c][j])))
    return {c: dict(zip(("moi_anh_test", "xoa_anh_co_lien_quan", "sach", "chenh_lech_tong", "giam_khi_xoa"), [round(float(z), 3) for z in (*np.mean(v, 0), np.mean([x[0] - x[2] for x in v]), np.mean([x[0] - x[1] for x in v]))])) for c, v in ra.items()}


def nap():
    L = O / "1_du_lieu" / "goi_cd"; nd = pd.read_csv(O / "3_ket_qua" / "notebook_3" / "anh.csv", dtype=str); Z = dict(np.load(L / "chia_cd.npz")); return nd, Z["cum"], Z, pd.read_csv(L / "cham_cd.csv"), json.loads((L / "tom_tat_cd.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); R = Path(sys.argv[1]) if len(sys.argv) > 1 else O / "3_ket_qua" / "goi_cd"; nd, cum, Z, cham, tt = nap(); P, cap, cau = doc(R); mk = hashlib.sha256((O / "1_du_lieu" / "KE_HOACH_GOI_CD.md").read_bytes()).hexdigest()[:16]
    assert cap and all(h["ma_chia"] == tt["ma_chia"] and h["ma_ke_hoach"] == mk and h["ma_nguon"] == cd.ma_tep(MA / "dg37_goi_cd.py") and h["epochs"] == 15 and h["che_do"] == "day_du" for h in cau), "kết quả thuộc kế hoạch, cách chia hoặc mã khác"
    ra = {"ma_ke_hoach": mk, "ma_chia": tt["ma_chia"], "so_luot": len(P), **tinh(nd, cum, Z, cham, P, cap)}; (R / "ket_qua_goi_cd.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: ra[k] for k in ("so_cap", "so_lop_tinh_f1", "diem", "gia_thuyet", "mo_ta", "phan_tram_loi_mat_di", "diem_thuong")}, ensure_ascii=False, indent=1)); print(pd.DataFrame({a: {b: f"{v['chenh'][0]:.2f} ({v['chenh'][1]:.2f}; {v['chenh'][2]:.2f})" for b, v in r.items()} for a, r in ra["muc_tang"].items()}).to_string())
