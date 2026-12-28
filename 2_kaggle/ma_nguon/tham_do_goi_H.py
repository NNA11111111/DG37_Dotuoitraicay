# DG37, goi H - THAM DO, viet SAU KHI thay ket qua: muc tang cua bo B den tu dau (theo lop), va bao nhieu phan do cac anh bi doan sai o MOI luot khi khong co ho hang (co the la nhan sai).
# Chay: python -B tham_do_goi_H.py  ->  3_ket_qua/goi_H/tham_do_goi_H.json
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; G = O / "3_ket_qua" / "goi_H"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_goi_cd as cd

nd = pd.read_csv(O / "3_ket_qua" / "notebook_3" / "anh.csv", dtype=str); y24 = cd.nhan_lop(nd, 24); H = np.load(O / "1_du_lieu" / "goi_h" / "chia_h.npz"); C = pd.read_csv(O / "1_du_lieu" / "goi_h" / "cham_h.csv"); cum = np.load(O / "1_du_lieu" / "goi_cd" / "chia_cd.npz")["cum"]; ten = (nd.nhan + " " + nd.loai).values; ra = {"ghi_chu": "Thăm dò, làm sau khi thấy kết quả. Không có khoảng tin cậy."}
for b in "BA":
    lop = np.unique(y24[H[f"{b}__goc_train_tep"]]); te = np.unique(H[f"{b}__goc_test_tep"]); D = []
    for r in range(5):
        q = C[(C.bo == b) & (C.lan == r)]; j = np.searchsorted(te, q.vt.values); T = q.muc.values == "T"
        for m in ("ResNet18", "MobileNetV2"):
            p1, p2 = (lop[np.load(G / f"H1__{b}{r:02d}__{m}__train{t}" / "du_doan.npz")["doan"].astype(int)[j]] for t in (1, 2)); D.append(pd.DataFrame({"lan": r, "mang": m, "vt": q.vt.values, "cum": cum[q.vt.values], "w": q.trong_so.values, "kieu": q.kieu.values, "co": np.where(T, p1, p2), "kh": np.where(T, p2, p1), "y": y24[q.vt.values]}))
    D = pd.concat(D, ignore_index=True); D["sk"], D["sc"] = D.kh != D.y, D.co != D.y; n = D.groupby("vt").sk.agg(["mean", "size"]); xau = n.index[(n["mean"] == 1) & (n["size"] == 10)]; f = lambda g, c: 100 * f1_score(g.y, g[c], sample_weight=g.w, labels=np.unique(g.y), average="macro", zero_division=0); acc = lambda g, c: 100 * np.average(g[c] == g.y, weights=g.w)
    tang = lambda X: [round(float(np.mean([h(g, "co") - h(g, "kh") for _, g in X.groupby(["lan", "mang"])])), 3) for h in (f, acc)]; Dx = D[D.vt.isin(xau)]
    ra[b] = {"MUC_TANG_[macro_f1,do_chinh_xac]": tang(D), "anh_sai_moi_luot": len(xau), "chiem_%_so_loi_khi_khong_co": round(100 * D.sk[D.vt.isin(xau)].sum() / max(D.sk.sum(), 1), 1), "dung_khi_co_ho_hang_%": round(100 * float((~Dx.sc).mean()), 1) if len(Dx) else None, "chi_nham_tuoi_hong_%": round(100 * float((Dx.kh // 2 == Dx.y // 2).mean()), 1) if len(Dx) else None, "theo_lop": pd.Series(ten[xau]).value_counts().to_dict(), "MUC_TANG_bo_cac_anh_do": tang(D[~D.vt.isin(xau)]),
             "muc_tang_do_chinh_xac_theo_lop": {k: round(float(100 * (g.sk.mean() - g.sc.mean())), 2) for k, g in D.groupby(D.vt.map(dict(enumerate(ten))))}, "muc_tang_bo_tung_loai_qua": {l: tang(D[~D.vt.map(dict(enumerate(nd.loai))).eq(l)])[0] for l in sorted(set(nd.loai.values[D.vt]))}, "ti_le_anh_train_moi_nua_tren_nguyen_ban": round(len(H[f"{b}0__1"]) / len(np.unique(H[f"{b}__goc_train_tep"])), 3)}
(G / "tham_do_goi_H.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(ra, ensure_ascii=False))
