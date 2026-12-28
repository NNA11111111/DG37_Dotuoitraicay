# DG37 - tinh them de kiem hai ban gop y cho v12. THAM DO, viet sau khi thay moi ket qua. Khong huan luyen, khong can anh.
# Chay: python -B kiem_gop_y_v12.py [a] [b] [c] [d]   (khong ghi gi = ca bon phan)  ->  3_ket_qua/so_lieu_kiem_gop_y_v12.json
#   a: Bang 2 tinh lai theo ba cach nhan anh ho hang    b: cach chia goc cua bo A va bo B    c: muc tang rieng sau lop cua bo A, lien ket theo ten tep    d: nhieu cua Thi nghiem 1, Delta_o so voi Delta, tran cua muc tang
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; R = O / "3_ket_qua"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_goi_cd as cd, phan_tich_goi_cd as pc
from dg37_goi1_phan_tich import gop_cap, t_hieu_chinh, tom

RA = R / "so_lieu_kiem_gop_y_v12.json"; ra = json.loads(RA.read_text(encoding="utf-8")) if RA.exists() else {"ghi_chu": "Thăm dò, viết sau khi thấy mọi kết quả."}; PH = sys.argv[1:] or list("abcd")
nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); n = len(nd); vi = {s: i for i, s in enumerate(nd.sha256)}; ma = lambda x: pd.factorize(x)[0]; TEN, CUM = ma(nd.cum_ten.values), ma(nd.cum.values)
E = pd.read_csv(R / "goi_E" / "cap_da_so.csv.gz"); F = np.load(R / "goi_F" / "do_giong_sscd.npz"); LOAI = nd.loai.values; NH = ma(nd.loai.values + "|" + nd.nhan.values)
GF = np.load(O / "1_du_lieu" / "goi_f" / "goi_f.npz"); assert len(F["cap_goi_e"]) == len(GF["a"]) and len(F["bam_a"]) == len(F["bam"])
ok = (E.b < n).values; ab = lambda g: np.c_[E.a.values[g], E.b.values[g]]; cung = lambda c: c[LOAI[c[:, 0]] == LOAI[c[:, 1]]]
diem = np.where(E.phan_chung >= .35, E.diem, 0); C_E = cung(ab(ok & (diem >= .8))); S_ = np.r_[np.c_[GF["a"], GF["b"]][F["cap_goi_e"] >= 7500].astype(int), np.c_[F["bam_a"], F["bam_b"]][F["bam"] >= 7500].astype(int)]; C_S = cung(S_)
print("cặp máy dò từ 0,80:", len(C_E), "| cặp SSCD từ 0,75 trong danh sách đã chấm:", len(C_S))


def tep_goc():
    t = pd.read_csv(R / "notebook_1" / "bam_ba_bo_cong_khai.csv"); t["i"] = t.sha256.map(vi); t = t.dropna(subset=["i"]).copy(); t["i"] = t.i.astype(int); t["test"] = t.tep.str.contains(r"(?i)(?:^|/)test/"); return t


if "a" in PH:
    T = tep_goc(); rng = np.random.default_rng(20261227); kq = {}
    for bo, chon in (("A", ["sriramr"]), ("B", ["swoyam2609"]), ("C", ["muhriddin"]), ("ABC", ["sriramr", "swoyam2609", "muhriddin"])):
        t = T[T.bo.isin(chon)]; anh = np.unique(t.i.values); trong = np.zeros(n, bool); trong[anh] = True; ce, cs = (c[trong[c[:, 0]] & trong[c[:, 1]]] for c in (C_E, C_S))
        def chay(i, nhom, lan):                                                   # i: anh cua tung don vi duoc chia (tep hoac anh); chia 80:20 trong tung loai qua va nhan
            o = []
            for _ in range(lan):
                u = rng.random(len(i)); r = pd.Series(u).groupby(nhom).rank(method="first").values; te = r <= np.round(.2 * np.bincount(nhom)[nhom]); m = np.zeros(n, bool); m[i[~te]] = True; q = np.unique(i[te])
                co = lambda c: np.isin(c[q], np.unique(c[i[~te]])); ten, bam = co(TEN) , co(CUM); e, s = (np.zeros(n, bool) for _ in range(2))
                for c, x in ((ce, e), (cs, s)):
                    x[c[:, 0][m[c[:, 1]]]] = True; x[c[:, 1][m[c[:, 0]]]] = True
                y = m[q]; o.append([y.mean(), (ten | y).mean(), (bam | y).mean(), (ten | y | e[q]).mean(), (ten | y | s[q]).mean()])
            return np.round(100 * np.mean(o, 0), 1).tolist()
        lan = 60 if bo == "ABC" else 100; cot = ["trung_byte", "theo_ten_tep", "cum_ma_bam", "ten_hoac_may_do_0.80", "ten_hoac_SSCD_0.75_trong_cap_da_cham"]
        kq[bo] = {"moi_tep": dict(zip(cot, chay(t.i.values, NH[t.i.values], lan))), "bo_trung_byte": dict(zip(cot, chay(anh, NH[anh], lan)))}; print(bo, kq[bo], flush=True)
    ra["a_bang_2"] = kq

if "b" in PH:
    T = tep_goc(); Z = np.load(O / "1_du_lieu" / "goi_cd" / "chia_cd.npz"); C3 = Z["cum"]; kq = {}
    for bo, ma_ in (("A", "sriramr"), ("B", "swoyam2609")):
        t = T[T.bo == ma_]; te, tr = (np.unique(t.i.values[t.test.values == x]) for x in (True, False)); byte = np.isin(te, tr); q = {"tep_train": int((~t.test).sum()), "tep_test": int(t.test.sum()), "anh_train": len(tr), "anh_test": len(te), "anh_test_trung_byte_%": round(100 * float(byte.mean()), 1)}
        for ten, c in (("ten", TEN), ("cum_may_do_2", C3)):
            lq = np.isin(c[te], c[tr]); ct, cr = np.unique(c[te]), np.unique(c[tr]); sach = ~np.isin(c[tr], ct); q[ten] = {"anh_test_co_ho_hang_%": round(100 * float(lq.mean()), 1), "nhom_test": len(ct), "nhom_train": len(cr), "anh_train_khong_dinh_test": int(sach.sum()), "nhom_train_khong_dinh_test": len(np.unique(c[tr][sach]))}
        x = pd.DataFrame({"l": LOAI[tr], "r": nd.nhan.values[tr], "s": ~np.isin(C3[tr], np.unique(C3[te]))}); q["train_theo_loai"] = {f"{a}|{b}": [int(len(g)), int(g.s.sum())] for (a, b), g in x.groupby(["l", "r"])}
        # hai nua: moi nua cum test giu anh ho hang o mot tap train; phan train khong dinh test o ca hai tap
        cc, m = np.unique(C3[tr][np.isin(C3[tr], C3[te])], return_counts=True); q["uoc_train_moi_nua_neu_chia_doi"] = int(sach.sum() + m.sum() / 2); kq[bo] = q; print(bo, json.dumps(q, ensure_ascii=False), flush=True)
    ra["b_cach_chia_goc"] = kq

if "c" in PH:
    nd_, cum, Z, cham, tt = pc.nap(); P, cap, _ = pc.doc(R / "goi_cd"); G = R / "goi_G"; MB = {(k, b): np.load(G / f"G3__{k:02d}__mbv2_24_tc__train{b}" / "du_doan.npz")["doan"].astype(int) for k in cap for b in (1, 2)}
    n24 = cd.nhan_lop(nd, 24); inA = np.isin(LOAI, ["Apple", "Banana", "Orange"]); K6 = np.array(sorted(set(n24[inA]))); assert len(K6) == 6; u, mc = np.unique(cum, return_inverse=True); C = len(u); LAN = 10000; rng = np.random.default_rng(53); B = {}; CH = ("r18_24_tc", "cnx_24_tc", "mbv2_24_tc")
    for k in cap:
        g = cham[cham.cap == k].reset_index(drop=True); j = np.searchsorted(Z[f"{k:02d}__test"], g.vt.values); m = g.muc.values; al = np.arange(len(g)); a_ = inA[g.vt.values]; L, D = al[(m != "khong") & (g.cung_ten.values == 1) & a_], al[(m == "khong") & a_]; w = g.trong_so.values.astype(float); y = n24[g.vt.values]
        for c in CH:
            p = [(MB[k, b] if c[0] == "m" else P[k, c, b])[j] for b in (1, 2)]; d_, h_ = np.where(m == "T", *p), np.where(m == "T", p[1], p[0]); dc = [(D, p[0][D], np.full(len(D), .5)), (D, p[1][D], np.full(len(D), .5))]
            B[c, "co_doi_chung", k] = [pc.bang(y, [(L, x[L], w[L]), *dc], 24) for x in (d_, h_)]; B[c, "chi_lien_quan", k] = [pc.bang(y, [(L, x[L], np.ones(len(L)))], 24) for x in (d_, h_)]; B["n", k] = mc[g.vt.values], len(L), len(D)
    H = {(c, t): np.zeros((LAN + 1, len(cap), 2), np.float32) for c in CH for t in ("co_doi_chung", "chi_lien_quan")}; X = {c: np.zeros((LAN + 1, len(cap), 2)) for c in CH}
    for a0 in range(0, LAN + 1, 1000):
        s = min(1000, LAN + 1 - a0); W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for i, k in enumerate(cap):
            Wk = W[:, B["n", k][0]].T
            for (c, t), h in H.items():
                r = [(M.T @ Wk).T for M in B[c, t, k]]; h[a0:a0 + s, i] = np.stack([pc.macro(x, K6) for x in r], 1)
                if t == "chi_lien_quan":
                    X[c][a0:a0 + s, i] = np.stack([x[:, 48:].sum(1) - x[:, :24].sum(1) for x in r], 1)
    ti = float(np.mean([len(Z[f"{k:02d}__test"]) / len(Z[f"{k:02d}__1"]) for k in cap])); kq = {"anh_lien_quan_moi_cap": round(float(np.mean([B["n", k][1] for k in cap])), 1), "anh_doi_chung_moi_cap": round(float(np.mean([B["n", k][2] for k in cap])), 1)}
    for t in ("co_doi_chung", "chi_lien_quan"):
        d = {c: H[c, t][..., 0] - H[c, t][..., 1] for c in CH}; d["hai_mang_24_lop"] = (d["r18_24_tc"] + d["cnx_24_tc"]) / 2
        kq[t] = {c: {"diem_co_khong": [round(float(z), 2) for z in H[c, t][0].mean(0)] if c in CH else None, "muc_tang": tom(gop_cap(v[:, :, None], 54)[:, 0]), "t_hieu_chinh": t_hieu_chinh(v[0].astype(float), ti), "tung_cap": [round(float(z), 2) for z in v[0]]} for c, v in d.items()}
    kq["loi_mat_di_%"] = {c: tom(100 * (1 - gop_cap(X[c], 54)[:, 0] / np.maximum(gop_cap(X[c], 54)[:, 1], 1e-9))) for c in CH}; ra["c_sau_lop_bo_A"] = kq; print(json.dumps(kq, ensure_ascii=False, indent=1))

if "d" in PH:
    y2 = (nd.nhan == "Rotten").astype(int).values; Z1 = np.load(R / "notebook_3" / "chia.npz"); q = pd.read_csv(R / "notebook_3" / "cham.csv", keep_default_na=False); q = q[q.nhom == "abc"].reset_index(drop=True); th = np.load(R / "notebook_4" / "thu_tu_anh.npy"); noi = np.full(n, -1); noi[th] = np.arange(len(th)); CH = [("DINOv2", "frozen"), ("DINOv2", "finetune"), ("ResNet18", "frozen"), ("ResNet18", "finetune"), ("ResNet18", "toan_mang")]
    f = lambda y, p, w: 100 * f1_score(y, p, average="macro", sample_weight=w); o = {}; rng = np.random.default_rng(1); trong, tach = [], []
    for k in range(10):
        g = q[q.cap == k]; vt = g.vt.values.astype(int); w = g.trong_so.values.astype(float); lq = (g.muc != "khong").values; te = Z1[f"test__{k:02d}"].astype(int); j = np.searchsorted(te, vt); y = y2[vt]
        for m, z in CH:
            a, b = ((np.load(R / "notebook_4" / f"abc__{k:02d}__{s}__{m}__{z}" / "du_doan.npy")[noi[vt]] >= .5).astype(int) for s in ("ro", "sach")); x = np.load(R / "goi_G" / f"G1__{k:02d}__{m}__{z}__thuong" / "du_doan.npz")["doan"].astype(int)[j]
            for t, s in (("chung", np.ones(len(g), bool)), ("lien_quan", lq), ("doi_chung", ~lq)):
                W = w if t == "chung" else np.ones(len(g)); r = [f(y[s], v[s], W[s]) for v in (a, b, x)]; o.setdefault((m + "|" + z, t), []).append((r[0] - r[1], r[2] - r[1], r[2] - r[0]))
            if z == "toan_mang":                                                   # dao dong do rut anh trong MOT cach chia (rut lai anh da cham, moi cum mot anh)
                tach.append([round(f(y, np.where(s_, a, b), w) - f(y, b, w), 2) for s_ in (lq, ~lq)])       # chi doi du doan o anh lien quan / chi o anh doi chung
                v = [f(y[i], a[i], w[i]) - f(y[i], b[i], w[i]) for i in (rng.integers(0, len(g), len(g)) for _ in range(200))]; trong.append((float(np.std(v)), int(((a == y) & (b != y) & lq).sum()), int(((a != y) & (b == y) & lq).sum()), int(((a == y) & (b != y) & ~lq).sum()), int(((a != y) & (b == y) & ~lq).sum())))
    ti = float(np.mean([len(Z1[f"test__{k:02d}"]) / len(Z1[f"abc__{k:02d}__ro"]) for k in range(10)])); tb = lambda t, i: np.mean([np.array(o[m + "|" + z, t])[:, i] for m, z in CH[:4]], 0); kq = {"ti_le_test_train": round(ti, 4)}
    kq["Delta_tung_cap_toan_mang"] = [round(v[0], 2) for v in o["ResNet18|toan_mang", "chung"]]; kq["lech_chuan_giua_cac_cap"] = {m + "|" + z: round(float(np.std([v[0] for v in o[m + "|" + z, "chung"]], ddof=1)), 2) for m, z in CH}; kq["toan_mang_lech_chuan_do_rut_anh_tung_cap"] = [round(v[0], 2) for v in trong]; kq["toan_mang_tach_[do_anh_lien_quan,do_anh_doi_chung]"] = tach; kq["toan_mang_doi_dung_sai_[lq_duoc,lq_mat,dc_duoc,dc_mat]"] = [v[1:] for v in trong]
    for ten, lay in (("TB4", tb), ("toan_mang", lambda t, i: np.array(o["ResNet18|toan_mang", t])[:, i])):
        kq[f"thuong_tru_ro|{ten}"] = {t: t_hieu_chinh(lay(t, 2), ti) for t in ("chung", "lien_quan", "doi_chung")}
    # tran cua muc tang o Thi nghiem 3: neu anh lien quan dung het khi da thay
    nd_, cum, Z, cham, tt = pc.nap(); P, cap, _ = pc.doc(R / "goi_cd"); n24 = cd.nhan_lop(nd, 24); K = np.array(sorted(set.intersection(*[set(n24[cham.vt[cham.cap == k]]) for k in cap]))); tr = {}
    for c in ("r18_24_tc", "cnx_24_tc"):
        v = []
        for k in cap:
            g = cham[cham.cap == k]; j = np.searchsorted(Z[f"{k:02d}__test"], g.vt.values); m = g.muc.values; w = g.trong_so.values.astype(float); y = n24[g.vt.values]; p1, p2 = P[k, c, 1][j], P[k, c, 2][j]; lq = m != "khong"; h = np.where(m == "T", p2, p1); d = np.where(m == "T", p1, p2); al = np.arange(len(g)); dc = [(al[~lq], p1[~lq], np.full((~lq).sum(), .5)), (al[~lq], p2[~lq], np.full((~lq).sum(), .5))]
            v.append([float(pc.macro(np.asarray(pc.bang(y, [(al[lq], x[lq], w[lq]), *dc], 24).sum(0)).ravel(), K)) for x in (d, h, y)])
        v = np.mean(v, 0); tr[c] = {"da_thay": round(v[0], 2), "chua_thay": round(v[1], 2), "muc_tang": round(v[0] - v[1], 2), "tran_neu_khong_con_loi_nao": round(v[2] - v[1], 2)}
    kq["tran_muc_tang_tn3"] = tr; ra["d_nhieu_va_tran"] = kq; print(json.dumps(kq, ensure_ascii=False, indent=1))

cu = json.loads(RA.read_text(encoding="utf-8")) if RA.exists() else {}; cu.update({k: v for k, v in ra.items() if k == "ghi_chu" or k[0] in PH}); RA.write_text(json.dumps(dict(sorted(cu.items(), key=lambda x: (x[0] != "ghi_chu", x[0]))), ensure_ascii=False, indent=1), encoding="utf-8")
