# DG37 - kiem hai ban gop y cho v7 (26/12/2026). THAM DO, viet sau khi thay ket qua. Khong dung ham phan tich cua du an, diem tinh bang sklearn.
# (a) tinh lai so chinh cua ba thi nghiem va case study tu DU DOAN THO; (b) can lai ti trong anh lien quan de so thi nghiem 1 voi 3; (c) loss da on dinh chua; (d) lien ket cua may do co noi nham nhan, nham loai qua khong; (e) lien quan theo ten tep o thi nghiem 3
# Chay: PYTHONPATH=. python -B kiem_gop_y_v7.py   (duoi mot phut)  ->  3_ket_qua/so_lieu_kiem_gop_y_v7.json
import json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.stdout.reconfigure(encoding="utf-8"); R = Path(__file__).resolve().parents[2] / "3_ket_qua"; ra = {"ghi_chu": "tham do, viet sau khi thay ket qua"}
nd = pd.read_csv(R / "notebook_3/anh.csv", dtype=str); hong = (nd.nhan == "Rotten").astype(int).values; ch = pd.read_csv(R / "notebook_3/cham.csv"); assert (nd.sha256.values[ch.vt.values] == ch.sha256.values).all()
F = lambda y, p, w=None: 100 * f1_score(y, p, labels=[0, 1], average="macro", sample_weight=w)
C5 = ("DINOv2__frozen", "DINOv2__finetune", "ResNet18__frozen", "ResNet18__finetune", "ResNet18__toan_mang"); P1 = {(k, b, c): (np.load(R / f"notebook_4/abc__{k:02d}__{b}__{c}/du_doan.npy") > .5).astype(int) for k in range(10) for b in ("ro", "sach") for c in C5}


def tn1(c, ti=None):
    """Diem ro, sach, muc tang. ti: ti trong mong muon cua anh lien quan trong tong trong so (None = nhu ke hoach)."""
    r = []
    for k in range(10):
        g = ch[(ch.nhom == "abc") & (ch.cap == k)]; w = g.trong_so.values.copy(); lq = (g.muc != "khong").values
        if ti:
            w[lq] *= ti / (1 - ti) * w[~lq].sum() / w[lq].sum()
        r.append([F(hong[g.vt], P1[k, b, c][g.vt], w) for b in ("ro", "sach")])
    r = np.array(r).mean(0); return [round(float(x), 4) for x in (*r, r[0] - r[1])]


g = ch[ch.nhom == "abc"]; ti1 = float(np.mean([v.trong_so[v.muc != "khong"].sum() / v.trong_so.sum() for _, v in g.groupby("cap")])); ra["ti_trong_lien_quan_tn1_%"] = round(100 * ti1, 1); ra["tn1"] = {c: tn1(c) for c in C5}; ra["tn1"]["TB4"] = round(float(np.mean([ra["tn1"][c][2] for c in C5[:4]])), 4)
# thi nghiem 2: gop du doan muoi phan
q = ch[ch.nhom == "A"]; ra["tn2"] = {}
for c in ("DINOv2__frozen", "ResNet18__finetune", "ResNet18__toan_mang"):
    s = [F(hong[q.vt], np.concatenate([(np.load(R / f"notebook_4/A__{k:02d}__{b}__{c}/du_doan.npy") > .5).astype(int)[v.vt] for k, v in q.groupby("cap")])) if (q.cap.values == np.sort(q.cap.values)).all() else None for b in ("ban_sao", "khac_anh", "xa_gio")]; ra["tn2"][c] = [round(x, 4) for x in s] + [round(s[0] - s[1], 4), round(s[1] - s[2], 4)]
ra["tn2"]["TB3"] = [round(float(np.mean([v[i] for v in list(ra["tn2"].values())])), 4) for i in (3, 4)]
# thi nghiem 3
Z = np.load(R.parent / "1_du_lieu/goi_cd/chia_cd.npz"); cc = pd.read_csv(R.parent / "1_du_lieu/goi_cd/cham_cd.csv"); import dg37_goi_cd as cd; n24 = cd.nhan_lop(nd, 24); CH = ("r18_2_tho", "r18_2_tc", "r18_24_tc", "cnx_24_tc"); T = {}
for k in range(10):
    v = cc[cc.cap == k]; j = np.searchsorted(Z[f"{k:02d}__test"], v.vt.values)
    for c in CH:
        a, b = (np.load(R / f"goi_cd/cap{k:02d}__{c}__train{i}/du_doan.npz")["doan"].astype(int)[j] for i in (1, 2)); x = (v.muc == "X").values; T[k, c] = (np.where(x, b, a), np.where(x, a, b), a, b)
lop = sorted(set.intersection(*[set(n24[v.vt]) for _, v in cc.groupby("cap")]))


def tn3(c, ti=None, ten=False):
    r, loi, tt = [], np.zeros(3), []
    for k in range(10):
        v = cc[cc.cap == k]; y = (n24 if "24" in c else hong)[v.vt]; w = v.trong_so.values.copy(); lq = (v.muc != "khong").values; dc = ~lq; lq = lq & ((v.cung_ten.values == 1) | (not ten)); co, kg, a, b = T[k, c]
        if ti:
            w[lq] *= ti / (1 - ti) * dc.sum() / w[lq].sum()
        yy = np.r_[y[lq], y[dc], y[dc]]; ww = np.r_[w[lq], np.full(2 * dc.sum(), .5)]; l = lop if "24" in c else [0, 1]; r.append([100 * f1_score(yy, np.r_[p[lq], a[dc], b[dc]], labels=l, average="macro", sample_weight=ww, zero_division=0) for p in (co, kg)]); loi += [(co[lq] != y[lq]).sum(), (kg[lq] != y[lq]).sum(), lq.sum()]; tt.append(w[lq].sum() / (w[lq].sum() + dc.sum()))
    r = np.array(r).mean(0); return {"diem": [round(float(x), 4) for x in (*r, r[0] - r[1])], "loi_mat_di_%": round(100 * (1 - loi[0] / loi[1]), 1), "loi": loi.astype(int).tolist(), "ti_trong_lien_quan_%": round(100 * float(np.mean(tt)), 1)}


ra["tn3"] = {c: tn3(c) for c in CH}; ra["tn3_chi_cung_ten"] = {c: tn3(c, ten=True) for c in CH}; ti3 = ra["tn3"]["r18_2_tho"]["ti_trong_lien_quan_%"] / 100
ra["can_ti_trong_resnet18_toan_mang"] = {"tn1 nhu ke hoach": ra["tn1"][C5[4]][2], "tn1 o ti trong cua tn3": tn1(C5[4], ti3)[2], "tn3 nhu ke hoach": ra["tn3"]["r18_2_tho"]["diem"][2], "tn3 o ti trong cua tn1": tn3("r18_2_tho", ti1)["diem"][2]}
# case study: du doan tho cua notebook 2, moi cum mot anh, trung binh ba hat giong
cs = {}
for f in sorted((R / "notebook_2").glob("*/du_doan_test.csv")):
    cs[f.parent.name] = pd.read_csv(f)
ra["case_study_so_luot"] = len(cs)
# loss
L = defaultdict(list)
for f in [*R.glob("notebook_4/abc*/metrics.json"), *R.glob("goi_cd/cap*/metrics.json")]:
    m = json.loads(f.read_text(encoding="utf-8")); h = m["cau_hinh"]; L[("tn3 " + h["cau_hinh"]) if "cau_hinh" in h else f"tn1 {h['mang']} {h['kieu']}", str(h.get("train", h.get("ben")))].append([e["train_loss"] for e in m["lich_su"]])
ra["loss"] = {f"{a}|{b}": {"epoch_1": round(float(np.mean(v, 0)[0]), 4), "epoch_12": round(float(np.mean(v, 0)[11]), 4), "epoch_15": round(float(np.mean(v, 0)[14]), 4), "giam_sau_epoch_12_%_tong": round(float(100 * (np.mean(v, 0)[11] - np.mean(v, 0)[14]) / (np.mean(v, 0)[0] - np.mean(v, 0)[14])), 2)} for (a, b), v in sorted(L.items())}
# do sach cua lien ket: may do khong biet nhan
x = pd.read_csv(R / "goi_E/cap_da_so.csv.gz", usecols=["a", "b", "diem", "phan_chung"]); x = x[(x.b < len(nd)) & (x.phan_chung >= .35)]; ten, L_, H_ = nd.cum_ten.values, nd.loai.values, nd.nhan.values; a, b = x.a.values, x.b.values; x = x.assign(cl=L_[a] == L_[b], cn=H_[a] == H_[b])[ten[a] != ten[b]]; ra["do_sach_lien_ket"] = {}
for t, lo, hi in (("duoi 0.3", -9, .3), ("0.5 den 0.8", .5, .8), ("tu 0.8", .8, 9), ("tu 0.92", .92, 9)):
    v = x[(x.diem >= lo) & (x.diem < hi)]; s = v[v.cl]; ra["do_sach_lien_ket"][t] = {"cap": len(v), "khac_loai_qua": int((~v.cl).sum()), "khac_loai_qua_%": round(100 * float((~v.cl).mean()), 2), "cung_loai_nguoc_nhan": int((~s.cn).sum()), "cung_loai_nguoc_nhan_%": round(100 * float((~s.cn).mean()), 2)}
# lien ket chi nho ma bam: phan duoc may do xac nhan o nguong 0,8 (cung cach tinh phan_tich_goi_E.py; ba nguong da co dung de doi chieu)
x = pd.read_csv(R / "goi_E/cap_da_so.csv.gz", usecols=["a", "b", "co", "diem", "phan_chung"]); m = (x.co & 4) > 0; x = x[m & (x.b < len(nd))]; cl = L_[x.a.values] == L_[x.b.values]; cn = H_[x.a.values] == H_[x.b.values]
def xac_nhan(t):
    ok = ((x.diem >= t) & (x.phan_chung >= .35)).values; f = lambda k: [round(100 * float(ok[k].mean()), 2), int(k.sum())]; return {"tat_ca": f(np.ones(len(x), bool)), "cung_loai_cung_nhan": f(cl & cn), "cung_loai_khac_nhan": f(cl & ~cn), "khac_loai_qua": f(~cl)}
_a = json.loads((R / "goi_E/ket_qua_goi_E.json").read_text(encoding="utf-8")); _b = json.loads((R / "goi_E/tham_do_nguong.json").read_text(encoding="utf-8"))["theo_nguong"]
assert xac_nhan(.92) == _a["lien_ket_ma_bam_duoc_xac_nhan"] and all(xac_nhan(float(t)) == _b[t]["lien_ket_ma_bam_duoc_xac_nhan"] for t in ("0.7", "0.5")), (xac_nhan(.92), _a["lien_ket_ma_bam_duoc_xac_nhan"])
ra["lien_ket_ma_bam_duoc_xac_nhan_0.8"] = xac_nhan(.8)
(R / "so_lieu_kiem_gop_y_v7.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps({k: v for k, v in ra.items() if k != "loss"}, ensure_ascii=False, indent=1)); print(max(v["giam_sau_epoch_12_%_tong"] for v in ra["loss"].values()))
