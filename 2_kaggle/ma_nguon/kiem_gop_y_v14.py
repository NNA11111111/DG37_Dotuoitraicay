# DG37 - tinh lai de kiem hai ban gop y cho v14. THAM DO, viet sau khi thay moi ket qua. Khong huan luyen, khong can anh.
# Chay: python -B kiem_gop_y_v14.py  ->  3_ket_qua/so_lieu_kiem_gop_y_v14.json      (can mang cho phan a; khoang hai phut)
# a: cham hai may do bang nhan soat tay cong khai cua nhom khac (240 cap anh bo A, giay phep MIT); chi doc qua mang, khong luu tep.
# b: thu muc co san cua bo B, tach theo loai lien ket; diem tren 2.698 anh con lai sau khi xoa tep giong het.
# c: thi nghiem thu hai, nhom chi co SSCD: muc tang theo do giong.
import csv, io, json, os, sys, urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import dg37_do_trung as dt, dg37_goi_cd as cd, dg37_goi_H as gh, phan_tich_goi_cd as pc
from dg37_goi1_phan_tich import gop_cap, tom

O = MA.parents[1]; R = O / "3_ket_qua"; LAN, HAT = int(os.environ.get("DG37_LAN", 10000)), 20261229; r2 = lambda v: round(float(v), 2)
URL = "https://raw.githubusercontent.com/ahmadfshalaldeh-bot/fruit-freshness-vgg16-benchmark/89d0b1b/v3/results/audit_verdicts/"


def nhan_ngoai(nd):
    t = pd.read_csv(R / "notebook_1" / "bam_ba_bo_cong_khai.csv", dtype=str); t = t[t.bo == "sriramr"]; sha = dict(zip(t.tep, t.sha256)); vi = {s: i for i, s in enumerate(nd.sha256)}; ten = nd.cum_ten.values
    x = pd.read_csv(R / "goi_E" / "cap_da_so.csv.gz"); x = x[(x.b < len(nd)) & (x.phan_chung >= .35)]; g = pd.DataFrame({"a": np.minimum(ten[x.a], ten[x.b]), "b": np.maximum(ten[x.a], ten[x.b]), "d": x.diem.values}).groupby(["a", "b"]).d.max().to_dict()
    D = np.load(R / "goi_F" / "do_giong_sscd.npz"); a, b, s = (D[k].astype(int) for k in ("sscd_a", "sscd_b", "sscd")); q = pd.DataFrame({"a": np.minimum(ten[a], ten[b]), "b": np.maximum(ten[a], ten[b]), "s": s / 1e4}).groupby(["a", "b"]).s.max().to_dict(); anh = {(min(i, j), max(i, j)): v / 1e4 for i, j, v in zip(a, b, s)}; ra, cap = {}, {}; gio = dt.gio_chup(nd)
    for f in ("band_pairs_audit.csv", "top100_pairs_audit.csv"):
        with urllib.request.urlopen(URL + f, timeout=60) as h:
            L = list(csv.DictReader(io.StringIO(h.read().decode("utf-8"))))
        cot = next(c for c in L[0] if c.startswith("verdict")); o = []
        for l in L:
            i, j = (vi[sha[l[k]]] for k in ("file_a", "file_b")); assert ten[i] != ten[j]; k = (min(ten[i], ten[j]), max(ten[i], ten[j])); o.append({"nhan": l[cot].strip()[0], "agree": l["author_check (agree / change)"], "cap": k, "do": g.get(k, 0.0), "sscd": q.get(k, 0.0), "sscd_anh": anh.get((min(i, j), max(i, j)), 0.0), "band": l.get("band", "top"), "lech_giay": abs(gio[i] - gio[j]), "cung_nhom": nd.loai[i] == nd.loai[j] and nd.nhan[i] == nd.nhan[j]})
        cap[f[:4]] = pd.DataFrame(o)
    T = pd.concat(cap.values(), ignore_index=True); T1 = T.drop_duplicates("cap"); ra["so_cap"], ra["so_cap_nhom_ten_khac_nhau"] = len(T), len(T1); ra["tac_gia_doi_nhan"] = int((T.agree != "agree").sum())
    for ten_, X in (*cap.items(), ("gop_moi_cap_nhom_mot_lan", T1)):
        ra[ten_] = {"nhan": X.nhan.value_counts().sort_index().to_dict()}
        for c, ng in (("do", .8), ("do", .5), ("do", .92), ("sscd", .75), ("sscd", .7), ("sscd_anh", .75)):
            m = X[c] >= ng; ra[ten_][f"{c}>={ng}"] = {"noi": int(m.sum()), "theo_nhan": {n: [int((m & (X.nhan == n)).sum()), int((X.nhan == n).sum())] for n in "abc"}}
    ca = T1[(T1["do"] >= .8) & (T1.sscd >= .75)]; ra["ca_hai_may_do_[noi,cung_anh]"] = [len(ca), int((ca.nhan == "a").sum())]; assert T.groupby("cap").nhan.nunique().max() == 1
    x = T1[T1.nhan == "a"]; assert x.lech_giay.notna().all(); ra["cung_anh_chup_lai"] = {"so_cap": len(x), "tren_10_phut": int((x.lech_giay > 600).sum()), "trong_60s": int((x.lech_giay <= 60).sum()), "trung_vi_giay": r2(x.lech_giay.median())}; ra["theo_dai"] = {b: {"nhan": v.nhan.value_counts().to_dict(), "do>=0.8": int((v.do >= .8).sum()), "sscd>=0.75": int((v.sscd >= .75).sum())} for b, v in cap["band"].groupby("band")}; return ra


def bo_b(nd):
    _, _, Z, _, _ = pc.nap(); cum = Z["cum"]; H = np.load(O / "1_du_lieu" / "goi_h" / "chia_h.npz"); cham = pd.read_csv(O / "1_du_lieu" / "goi_h" / "cham_h.csv"); te = np.unique(H["B__goc_test_tep"]); y_, K = gh.nhan(nd, H, ("H1", "B", 0, "", "")); y = y_[te]; q = cham[cham.bo == "B"]; _, cm = np.unique(cum[te], return_inverse=True); rng = np.random.default_rng(HAT); S = {}; loai = nd.loai.values; loai_theo = {}
    nhom = {"tat_ca": lambda g: np.ones(len(g), bool), "byte": lambda g: g.kieu.values == "byte", "khac": lambda g: g.kieu.values != "byte", "byte|tao_chuoi_cam": lambda g: (g.kieu.values == "byte") & np.isin(loai[g.vt], ["Apple", "Banana", "Orange"]), "khac|tao_chuoi_cam": lambda g: (g.kieu.values != "byte") & np.isin(loai[g.vt], ["Apple", "Banana", "Orange"]), "byte|loai_khac": lambda g: (g.kieu.values == "byte") & ~np.isin(loai[g.vt], ["Apple", "Banana", "Orange"])}
    W = np.bincount((rng.integers(0, cm.max() + 1, (LAN + 1, cm.max() + 1)) + np.arange(LAN + 1)[:, None] * (cm.max() + 1)).ravel(), minlength=(LAN + 1) * (cm.max() + 1)).reshape(LAN + 1, -1).astype(np.float32); W[0] = 1
    for r in range(gh.SO_DOI):
        g = q[q.lan == r]; j = np.searchsorted(te, g.vt.values); w = g.trong_so.values.astype(float); X = g.muc.values == "X"
        for m in gh.MANG:
            p1, p2, pg = (np.load(R / "goi_H" / gh.ten_luot("H1", "B", r, m, t) / "du_doan.npz")["doan"].astype(int)[j] for t in ("1", "2", "goc")); D = {"co": np.where(X, p2, p1) == y[j], "khong": np.where(X, p1, p2) == y[j], "thuong": pg == y[j]}
            for n, f in nhom.items():
                s = f(g); u = np.bincount(cm[j], w * s, cm.max() + 1); mau = W @ u
                for t, d in D.items():
                    S.setdefault((n, t), np.zeros((LAN + 1, gh.SO_DOI, 2)))[:, r, gh.MANG.index(m)] = 100 * (W @ np.bincount(cm[j], w * s * d, cm.max() + 1)) / np.maximum(mau, 1e-9)
                S.setdefault((n, "ti_trong"), np.zeros((LAN + 1, gh.SO_DOI, 2)))[:, r, gh.MANG.index(m)] = 100 * mau / np.maximum(W @ np.bincount(cm[j], w, cm.max() + 1), 1e-9)
        loai_theo = {n: g[f(g)].vt.map(lambda v: loai[v]).value_counts().to_dict() for n, f in nhom.items() if "|" not in n}
    gon = lambda v: tom(gop_cap(v, HAT + 1).mean(1)); tb = lambda v: r2(v[0].mean()); ra = {"loai_qua_moi_nhom": loai_theo}
    for n in nhom:
        ra[n] = {"ti_trong_%": tb(S[n, "ti_trong"]), "dung_co_%": tb(S[n, "co"]), "dung_khong_%": tb(S[n, "khong"]), "dung_mo_hinh_thuong_%": tb(S[n, "thuong"]), "muc_tang": gon(S[n, "co"] - S[n, "khong"])}
    gop = lambda n: S[n, "ti_trong"] / 100 * (S[n, "co"] - S[n, "khong"]); ra["phan_gop_vao_muc_tang_chung"] = {n: gon(gop(n)) for n in ("byte", "khac")}
    ra["giam_neu_anh_con_lai_sach_han"] = gon(S["tat_ca", "thuong"] - S["khac", "khong"]); ra["giam_that_khi_xoa"] = gon(S["tat_ca", "thuong"] - S["khac", "thuong"]); return ra


def nhom_sscd(nd):
    c = pd.read_csv(O / "1_du_lieu" / "goi_cd" / "cham_cd.csv"); Z = np.load(O / "1_du_lieu" / "goi_cd" / "chia_cd.npz"); S = np.load(R / "goi_F" / "do_giong_sscd.npz"); y = cd.nhan_lop(nd, 24); c = c[c.muc != "khong"].reset_index(drop=True); vt, cap, X = c.vt.values.astype(int), c.cap.values, c.muc.values == "X"; da, co, kh = np.empty(len(c)), np.empty((len(c), 2), bool), np.empty((len(c), 2), bool)
    for k in range(10):
        i = np.flatnonzero(cap == k); j = np.searchsorted(S[f"tn3_{k}_vt"], vt[i]); x = X[i]; da[i] = np.where(x, S[f"tn3_{k}_train2"][j], S[f"tn3_{k}_train1"][j]) / 1e4; t = np.searchsorted(Z[f"{k:02d}__test"], vt[i])
        for h, m in enumerate(("r18_24_tc", "cnx_24_tc")):
            p1, p2 = (np.load(R / "goi_cd" / f"cap{k:02d}__{m}__train{z}" / "du_doan.npz")["doan"].astype(int)[t] for z in (1, 2)); co[i, h], kh[i, h] = np.where(x, p2, p1) == y[vt[i]], np.where(x, p1, p2) == y[vt[i]]
    s = (c.cung_ten.values == 0) & (da >= .75); _, cm = np.unique(Z["cum"][vt], return_inverse=True); rng = np.random.default_rng(HAT + 2); C = cm.max() + 1; ra = {"luot_cham": int(s.sum())}
    W = np.bincount((rng.integers(0, C, (LAN + 1, C)) + np.arange(LAN + 1)[:, None] * C).ravel(), minlength=(LAN + 1) * C).reshape(LAN + 1, C).astype(np.float32); W[0] = 1; Q = rng.multinomial(10, np.full(10, .1), size=LAN + 1).astype(np.float32); Q[0] = 1
    for n, m in {"0.75-0.80": (.75, .8), "0.80-0.85": (.8, .85), "0.85-0.90": (.85, .9), "0.90-0.95": (.9, .95), "0.95-1.00": (.95, 1.01), "tu_0.90": (.9, 1.01), "duoi_0.90": (.75, .9)}.items():
        z = s & (da >= m[0]) & (da < m[1]); e = cm[z] * 10 + cap[z]; dem = lambda v: np.bincount(e, v, C * 10).reshape(C, 10).astype(np.float32); N, A, B = (np.einsum("bk,bk->b", W @ dem(v), Q) for v in (np.ones(z.sum()), co[z].mean(1), kh[z].mean(1))); ra[n] = {"luot_cham": int(z.sum()), "dung_khong_%": r2(100 * B[0] / N[0]), "dung_co_%": r2(100 * A[0] / N[0]), "muc_tang": tom(100 * (A - B) / N), "loi_mat_di_%": tom(100 * (A - B) / np.maximum(N - B, 1e-9))}
    return ra


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); cu = R / "so_lieu_kiem_gop_y_v14.json"
    try:
        a = nhan_ngoai(nd)
    except OSError as e:                                                     # khong co mang: giu ket qua phan a da luu
        print("Không đọc được nhãn trên mạng, giữ kết quả phần a đã lưu:", e, file=sys.stderr); a = json.loads(cu.read_text(encoding="utf-8"))["a_nhan_soat_tay_cua_nhom_khac"]
    ra = {"ghi_chu": "Thăm dò, viết sau khi thấy mọi kết quả. [ước lượng, cận dưới, cận trên 95%], điểm phần trăm.", "a_nhan_soat_tay_cua_nhom_khac": a, "b_bo_B_theo_loai_lien_ket": bo_b(nd), "c_nhom_chi_co_SSCD": nhom_sscd(nd)}
    if LAN == 10000:
        cu.write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(ra, ensure_ascii=False))
