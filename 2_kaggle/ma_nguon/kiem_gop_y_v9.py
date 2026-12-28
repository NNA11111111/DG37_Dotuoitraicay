# DG37 - tinh them de kiem hai ban gop y cho v9. THAM DO, viet sau khi thay moi ket qua. Khong huan luyen, khong can anh.
# Chay: python -B kiem_gop_y_v9.py  ->  3_ket_qua/so_lieu_kiem_gop_y_v9.json
# Chia anh lien quan (co anh ho hang trong train "da thay") thanh ba nhom theo do chac cua lien ket:
#   ten  : co anh cung ten goc trong train da thay (khong phu thuoc may do nao)
#   sscd : khong co anh cung ten, nhung SSCD thay anh khop (cosin >= 0,75, cung loai qua) trong train da thay
#   con  : khong co ca hai; chi co ma bam (thi nghiem 1) hoac may do goi E (thi nghiem 3)
# Do bang DO CHINH XAC (phan tram anh dung), vi moi nhom co it loai qua khac nhau nen Macro-F1 cua cac nhom khong so duoc voi nhau.
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True; O = Path(__file__).resolve().parents[2]; R = O / "3_ket_qua"; sys.path.insert(0, str(Path(__file__).parent))
import dg37_goi_cd as cd

LAN, HAT, T = 10000, 20261226, 7500; D = np.load(R / "goi_F" / "do_giong_sscd.npz"); nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); ra = {"ghi_chu": "Thăm dò, viết sau khi thấy mọi kết quả. Khoảng 95% rút lại cụm (chung cho mười cách chia) và rút lại cách chia."}


def lay(c, a, b, k_):
    x, y = (np.empty(len(c), int) for _ in range(2))
    for k in range(10):
        i = np.flatnonzero(c.cap.values == k); p = {u: n for n, u in enumerate(D[f"{k_}_{k}_vt"].astype(int))}; r = [p[u] for u in c.vt.values[i].astype(int)]; x[i], y[i] = D[f"{k_}_{k}_{a}"][r], D[f"{k_}_{k}_{b}"][r]
    return x, y


def rut(cum, cap, g, bo_, hat=HAT):
    """bo_: {ten: (co, khong)}, moi cai (anh, cau hinh) dung/sai khi train co / khong co anh ho hang. Tra ve muc tang do chinh xac (diem %), ti le loi mat di, kem khoang. Moi bo_ dung chung cac lan rut."""
    i = np.flatnonzero(g); _, m = np.unique(cum[i], return_inverse=True); C = m.max() + 1; e = m * 10 + cap[i]; dem = lambda x: np.stack([np.bincount(e, x[i][:, z].astype(float), C * 10).reshape(C, 10) for z in range(x.shape[1])], 2)
    n = np.bincount(e, minlength=C * 10).reshape(C, 10).astype(np.float32); AB = {t: (dem(a).astype(np.float32), dem(b).astype(np.float32)) for t, (a, b) in bo_.items()}; rng = np.random.default_rng(hat); V, E = {t: [] for t in bo_}, {t: [] for t in bo_}
    for s in range(0, LAN + 1, 500):
        q = min(500, LAN + 1 - s); W = np.bincount((rng.integers(0, C, (q, C)) + np.arange(q)[:, None] * C).ravel(), minlength=q * C).reshape(q, C).astype(np.float32); S = rng.integers(0, 10, (q, 10)); h = np.arange(q)[:, None]
        if s == 0:
            W[0], S[0] = 1, np.arange(10)
        N = (W @ n)[h, S]
        for t, (a, b) in AB.items():
            A, B = (np.stack([(W @ x[..., z])[h, S] for z in range(x.shape[2])], 2) for x in (a, b)); V[t].append(100 * ((A - B) / N[..., None]).mean((1, 2))); e0, e1 = (N[..., None] - B).sum((1, 2)), (N[..., None] - A).sum((1, 2)); E[t].append(100 * (e0 - e1) / e0)
    f = lambda v: [round(float(z), 3) for z in (v[0], *np.nanpercentile(v[1:], [2.5, 97.5]))]; N0 = n.sum(0)[:, None]
    return {t: {"luot_cham": int(len(i)), "cum": int(C), "dung_co_%": round(100 * float((a.sum(0) / N0).mean()), 2), "dung_khong_%": round(100 * float((b.sum(0) / N0).mean()), 2), "tang_diem_%": f(np.concatenate(V[t])), "loi_mat_di_%": f(np.concatenate(E[t])), "so_loi_khong_co": [int(z) for z in n.sum() - b.sum((0, 1))], "so_loi_co": [int(z) for z in n.sum() - a.sum((0, 1))]} for t, (a, b) in AB.items()}


y2, y24 = (nd.nhan == "Rotten").astype(int).values, cd.nhan_lop(nd, 24); LOAI = nd.loai.values; bo = np.where(nd.cac_bo.str.contains("sriramr"), "A", np.where(nd.cac_bo.str.contains("swoyam"), "B", "C"))
# ================= thi nghiem 1 =================
q = pd.read_csv(R / "notebook_3" / "cham.csv", keep_default_na=False); q = q[q.nhom == "abc"].reset_index(drop=True); vt, cap = q.vt.values.astype(int), q.cap.values.astype(int); cum = nd.cum.values[vt]; ro, sa = lay(q, "ro", "sach", "tn1"); w = q.trong_so.values.astype(float)
CH = [("DINOv2", "frozen"), ("DINOv2", "finetune"), ("ResNet18", "frozen"), ("ResNet18", "finetune"), ("ResNet18", "toan_mang")]; noi = np.full(len(nd), -1); th = np.load(R / "notebook_4" / "thu_tu_anh.npy"); noi[th] = np.arange(len(th)); assert (noi[vt] >= 0).all()
dung = {b: np.stack([np.concatenate([np.load(R / "notebook_4" / f"abc__{k:02d}__{b}__{m}__{z}" / "du_doan.npy")[noi[vt[cap == k]]] >= .5 for k in range(10)]) for m, z in CH], 1) for b in ("ro", "sach")}; assert (np.diff(cap) >= 0).all(); dung = {b: v == y2[vt][:, None] for b, v in dung.items()}
ten, lq = (q.muc == "cung_anh_goc").values, (q.muc != "khong").values; N1 = {"ten": ten, "sscd": lq & ~ten & (ro >= T), "con": lq & ~ten & (ro < T), "ca_lien_quan": lq, "doi_chung": ~lq, "doi_chung_sscd_khong_thay_o_ca_hai": ~lq & (ro < T) & (sa < T), "doi_chung_sscd_thay_o_ca_hai": ~lq & (ro >= T) & (sa >= T), "ten_va_train_sach_khong_con": ten & (sa < T), "sscd_va_train_sach_khong_con": lq & ~ten & (ro >= T) & (sa < T)}
ra["thi_nghiem_1"] = {k: {**rut(cum, cap, g, {"bon_cau_hinh": (dung["ro"][:, :4], dung["sach"][:, :4]), "resnet18_toan_mang": (dung["ro"][:, 4:], dung["sach"][:, 4:])}), "bo_%": {b: round(100 * float((bo[vt[g]] == b).mean()), 1) for b in "ABC"}} for k, g in N1.items()}
# ================= thi nghiem 3 =================
c = pd.read_csv(O / "1_du_lieu" / "goi_cd" / "cham_cd.csv"); Z = np.load(O / "1_du_lieu" / "goi_cd" / "chia_cd.npz"); vt, cap, m = c.vt.values.astype(int), c.cap.values.astype(int), c.muc.values; cum = Z["cum"][vt]; a, b = lay(c, "train1", "train2", "tn3"); da, chua = np.where(m == "X", b, a), np.where(m == "X", a, b); lq, ten = m != "khong", (c.cung_ten.values == 1) & (m != "khong"); assert (np.diff(cap) >= 0).all()
C4 = ("r18_2_tho", "r18_2_tc", "r18_24_tc", "cnx_24_tc"); P = {}
for h in C4:
    p1, p2 = (np.concatenate([np.load(R / "goi_cd" / f"cap{k:02d}__{h}__train{z}" / "du_doan.npz")["doan"].astype(int)[np.searchsorted(Z[f"{k:02d}__test"], vt[cap == k])] for k in range(10)]) for z in (1, 2)); y = y24[vt] if "_24_" in h else y2[vt]; P[h] = np.where(m == "X", p2, p1) == y, np.where(m == "X", p1, p2) == y, p1, p2, y
assert all((np.diff(Z[f"{k:02d}__test"]) > 0).all() for k in range(10)); N3 = {"ten": ten, "sscd": lq & ~ten & (da >= T), "con": lq & ~ten & (da < T), "ca_lien_quan": lq, "ten_va_train_kia_khong_con": ten & (chua < T), "sscd_va_train_kia_khong_con": lq & ~ten & (da >= T) & (chua < T)}
S = lambda ds, i: np.stack([P[h][i] for h in ds], 1)
ra["thi_nghiem_3"] = {k: {**rut(cum, cap, g, {"hai_mang_24_lop": (S(C4[2:], 0), S(C4[2:], 1)), **{h: (S([h], 0), S([h], 1)) for h in C4}}), "bo_%": {z: round(100 * float((bo[vt[g]] == z).mean()), 1) for z in "ABC"}, "so_loai_qua": int(len(set(LOAI[vt[g]])))} for k, g in N3.items()}
# trong cung bo A: nhom ten so voi nhom khac thi khong co (bo A deu co ten); con lai: bo B, C theo nhom sscd / con
# ================= thu hang mang: co lan nao dao khong =================
K = json.loads((R / "goi_cd" / "ket_qua_goi_cd.json").read_text(encoding="utf-8")); F = {}
from sklearn.metrics import f1_score
lop = sorted(set.intersection(*[set(y24[vt[cap == k]]) for k in range(10)])); wt = c.trong_so.values
for h in C4[2:]:
    for t in (0, 1):
        o = []
        for k in range(10):
            i = np.flatnonzero(cap == k); dc = ~lq[i]; p1, p2, Y, X = P[h][2][i], P[h][3][i], P[h][4][i], m[i]; s = np.where(X == "X", p2, p1) if t == 0 else np.where(X == "X", p1, p2); o.append(100 * f1_score(np.r_[Y[~dc], Y[dc], Y[dc]], np.r_[s[~dc], p1[dc], p2[dc]], labels=lop, average="macro", zero_division=0, sample_weight=np.r_[wt[i][~dc], np.full(2 * dc.sum(), .5)]))
        F[h, t] = np.array(o)
assert abs(F["r18_24_tc", 0].mean() - K["diem"]["chinh|r18_24_tc"][0]) < .01 and abs(F["cnx_24_tc", 1].mean() - K["diem"]["chinh|cnx_24_tc"][1]) < .01
r, x = "r18_24_tc", "cnx_24_tc"; ra["thu_hang_24_lop"] = {"convnext_hon_resnet_khi_ca_hai_khong_co_%cap": int((F[x, 1] > F[r, 1]).sum()), "convnext_hon_resnet_khi_ca_hai_co_%cap": int((F[x, 0] > F[r, 0]).sum()), "resnet_co_ho_hang_tru_convnext_khong_co": [round(float((F[r, 0] - F[x, 1]).mean()), 3), int((F[r, 0] > F[x, 1]).sum())]}
# ================= so anh dung them =================
ra["so_anh_dung_them_moi_cap_tn3"] = {h: round(float((P[h][0][lq].sum() - P[h][1][lq].sum()) / 10), 1) for h in C4}; ra["so_anh_lien_quan_moi_cap_tn3"] = round(lq.sum() / 10, 1)
(R / "so_lieu_kiem_gop_y_v9.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
for tn, ch in (("thi_nghiem_1", "bon_cau_hinh"), ("thi_nghiem_1", "resnet18_toan_mang"), ("thi_nghiem_3", "hai_mang_24_lop"), ("thi_nghiem_3", "r18_24_tc"), ("thi_nghiem_3", "cnx_24_tc"), ("thi_nghiem_3", "r18_2_tho"), ("thi_nghiem_3", "r18_2_tc")):
    print("==", tn, ch)
    for k, v in ra[tn].items():
        z = v[ch]; print(f"  {k:38s} lượt {z['luot_cham']:6d} cụm {z['cum']:5d} | đúng {z['dung_khong_%']:6.2f} -> {z['dung_co_%']:6.2f} | tăng {z['tang_diem_%']} | lỗi mất {z['loi_mat_di_%']} | bộ {v['bo_%']}")
print(ra["thu_hang_24_lop"], ra["so_anh_dung_them_moi_cap_tn3"], ra["so_anh_lien_quan_moi_cap_tn3"])
