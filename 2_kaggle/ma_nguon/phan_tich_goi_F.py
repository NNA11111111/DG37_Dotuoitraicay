# DG37, goi F - tinh ket qua theo 1_du_lieu/KE_HOACH_GOI_F.md. Viet va thu bang ket qua gia lap TRUOC KHI chay notebook 8.
# Doc 3_ket_qua/goi_F (giai nen dg37_goi_F.zip) va du doan cu cua notebook 4, notebook 7. Khong huan luyen, khong can anh. Ghi 3_ket_qua/goi_F/ket_qua_goi_F.json.
# SUA 26/12/2026, SAU KHI thay ket qua: goi_f.npz luu diem am duoi dang uint16 nen 520 cap diem am bi dem nham vao nhom "tu_0.8" (86,39% -> 88,84%). Doc lai bang int16, va nhom "duoi_0.3" tinh ca diem am. Chi sua hai cho nay. Ban cu: ket_qua_goi_F_truoc_khi_sua.json
# Chay: python -B phan_tich_goi_F.py [thu muc ket qua goi F]      (khoang hai phut; cac nguong chay song song)
import hashlib, json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import dg37_do_trung as dt
import dg37_goi1_phan_tich as pt
import dg37_goi_F as gf
import phan_tich_goi_cd as pc

O = MA.parents[1]; R = O / "3_ket_qua"; F_ = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "goi_F"; LAN = 10000
phan = lambda ok, m=None: (lambda v: [round(100 * float(v.mean()), 2) if len(v) else None, int(len(v))])(ok if m is None else ok[m])


def nap():
    nd = pd.read_csv(R / "notebook_3" / "anh.csv", dtype=str); return nd, dict(np.load(F_ / "do_giong_sscd.npz"))


def nguong(nd, D):
    """max(0,75; nguong thap nhat de toi da 0,1% cap khac loai qua cua nua 0 lot qua). Don vi 10000 x cosin."""
    h = dt.nua(nd.cum_ten.values)[D["am"]] == 0; u = np.sort(D["am_khac_loai"][h].astype(int))[::-1]; return max(7500, int(u[math.floor(.001 * len(u))]) + 1), int(h.sum())


def kiem_tn3(D, cham, t):
    """Voi moi anh cham cua thi nghiem 3: co anh SSCD >= t trong train da thay / chua thay (doi chung: train 1 / train 2)."""
    a, b = np.zeros(len(cham), bool), np.zeros(len(cham), bool)
    for k in range(10):
        i = np.flatnonzero(cham.cap.values == k); j = np.searchsorted(D[f"tn3_{k}_vt"], cham.vt.values[i]); assert (D[f"tn3_{k}_vt"][j] == cham.vt.values[i]).all(); u, v = D[f"tn3_{k}_train1"][j] >= t, D[f"tn3_{k}_train2"][j] >= t; x = cham.muc.values[i] == "X"; a[i], b[i] = np.where(x, v, u), np.where(x, u, v)
    return a, b


def muc_tang_tn3(viec):
    t, lan = viec; nd, D = nap(); nd, cum, Z, cham, _ = pc.nap(); P, cap, _ = pc.doc(R / "goi_cd"); assert len(cap) == 10; a, b = kiem_tn3(D, cham, t); lq = cham.muc.values != "khong"; giu = np.where(lq, a & ~b, ~a & ~b)
    r = pc.tinh(nd, cum, Z, cham[giu].reset_index(drop=True), P, cap, lan); m = r["muc_tang"]; g = lambda v: {"chenh": v["chenh"], "p": v["p"], "t_hieu_chinh": v["t_hieu_chinh"], "tung_cap": v["tung_cap"]}
    return t, {"anh_giu": {"lien_quan": phan(giu, lq), "doi_chung": phan(giu, ~lq)}, "so_lop_tinh_f1": r["so_lop_tinh_f1"], "diem": {k: v for k, v in r["diem"].items()}, "chinh": {k: g(v) for k, v in m["chinh"].items()}, "lien_quan": {k: g(v) for k, v in m["lien_quan"].items()}, "phan_tram_loi_mat_di": r["phan_tram_loi_mat_di"]}


def tn1(nd, D, ds, lan=LAN):
    """Muc tang cua thi nghiem 1 tren anh da kiem, rut lai cum cu va cap chia nhu so chinh cua bai."""
    _, y, _, _, X_ = pt.doc_ket_qua(R / "notebook_3", R / "notebook_4"); q, yy, X = X_["abc"]; q = q.reset_index(drop=True); ro, sa = np.empty(len(q), int), np.empty(len(q), int)
    for k in range(10):
        i = np.flatnonzero(q.cap.values == k); s = np.argsort(D[f"tn1_{k}_vt"], kind="stable"); j = s[np.searchsorted(D[f"tn1_{k}_vt"][s], q.vt.values[i])]; assert (D[f"tn1_{k}_vt"][j] == q.vt.values[i]).all(); ro[i], sa[i] = D[f"tn1_{k}_ro"][j], D[f"tn1_{k}_sach"][j]
    lq = (q.muc != "khong").values; nhom = {"tat_ca": lambda v: v.trong_so.values}; q["lq"] = lq
    for t in ds:
        q[f"g{t}"] = np.where(lq, (ro >= t) & (sa < t), (ro < t) & (sa < t)); nhom[f"da_kiem|{t}"] = lambda v, t=t: v.trong_so.values * v[f"g{t}"].values; nhom[f"lien_quan|{t}"] = lambda v, t=t: (v.lq & v[f"g{t}"]).values
    H, _ = pt.rut_abc(q, sorted(X), yy, X, nhom, lan); G = {k: pt.gop_cap(h) for k, h in H.items()}; gon = lambda v: {"TB4": pt.tom(v[:, :4].mean(1)), **{c: pt.tom(v[:, i]) for i, c in enumerate(pt.CH5)}}; assert abs(gon(G["tat_ca"])["TB4"][0] - .6375) < 1e-3
    tl = {t: {"lien_quan_co_trong_train_ro": phan(ro >= t, lq), "lien_quan_co_trong_train_sach": phan(sa >= t, lq), "doi_chung_co_trong_train_ro": phan(ro >= t, ~lq), "doi_chung_co_trong_train_sach": phan(sa >= t, ~lq), "giu_lien_quan": phan(q[f"g{t}"].values, lq), "giu_doi_chung": phan(q[f"g{t}"].values, ~lq)} for t in ds}
    return tl, {t: {"chung": gon(G[f"da_kiem|{t}"]), "lien_quan": gon(G[f"lien_quan|{t}"])} for t in ds}


def ty_le(nd, D, t):
    ten, loai, nhan = nd.cum_ten.values, nd.loai.values, nd.nhan.values; h1 = dt.nua(ten) == 1; tep = nd.tep.str.split("/").str[-1]; ra = {}
    kieu = tep.str.extract(r"^((?:rotated_by_\d+|translation|vertical_flip|saltandpepper))")[0].fillna("?").values[D["boA_ban"]]; h = h1[D["boA_goc"]]; ok = D["boA"] >= t; bt = gf.bo_abc(nd)[D["tao_goc"]]; ht = h1[D["tao_goc"]]; ha = h1[D["am"]]; co = D["am_nguoc_nhan_j"] >= 0
    ra["cham_sscd"] = {"bo_A_tung_kieu": {k: phan(ok, h & (kieu == k)) for k in sorted(set(kieu))}, "bo_A_xoay_va_dich": phan(ok, h & np.isin(kieu, [f"rotated_by_{g}" for g in (15, 30, 45, 60, 75)] + ["translation"])), "tu_bien_dang": {b: phan(D["tao"] >= t, ht & (bt == b)) for b in "BC"}, "nham_khac_loai_qua": phan(D["am_khac_loai"] >= t, ha), "nham_nguoc_nhan": phan(D["am_nguoc_nhan"] >= t, ha & co)}
    g = np.load(O / "1_du_lieu" / "goi_f" / "goi_f.npz"); a, b, d = g["a"].astype(int), g["b"].astype(int), g["d"].astype(np.int16).astype(int); cl, cn = loai[a] == loai[b], nhan[a] == nhan[b]; ok = D["cap_goi_e"] >= t; k = lambda lo, hi: (d >= lo) & (d < hi)
    ra["doi_chieu_goi_e"] = {t_: {"cung_loai_qua": phan(ok, k(*v) & cl), "cung_loai_nguoc_nhan": phan(ok, k(*v) & cl & ~cn)} for t_, v in {"tu_0.8": (8000, 99999), "0.5_den_0.8": (5000, 8000), "0.3_den_0.5": (3000, 5000), "duoi_0.3": (-10001, 3000)}.items()}
    a, b = D["bam_a"].astype(int), D["bam_b"].astype(int); cl, cn = loai[a] == loai[b], nhan[a] == nhan[b]; ok = D["bam"] >= t; ra["lien_ket_ma_bam_duoc_xac_nhan"] = {"tat_ca": phan(ok), "cung_loai_cung_nhan": phan(ok, cl & cn), "cung_loai_nguoc_nhan": phan(ok, cl & ~cn), "khac_loai_qua": phan(ok, ~cl)}
    cham = pd.read_csv(O / "1_du_lieu" / "goi_cd" / "cham_cd.csv"); u, v = kiem_tn3(D, cham, t); lq = cham.muc.values != "khong"; ct = cham.cung_ten.values == 1; ra["tn3"] = {"lien_quan_co_trong_train_da_thay": phan(u, lq), "trong_do_chi_nho_may_do": phan(u, lq & ~ct), "lien_quan_co_trong_train_chua_thay": phan(v, lq), "doi_chung_co_trong_train_1": phan(u, ~lq), "doi_chung_co_trong_train_2": phan(v, ~lq)}
    ra["test_ngau_nhien_co_ban_sao"] = phan(np.concatenate([D[f"test_{k}"] >= t for k in range(10)])); return ra


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); thu = bool(os.environ.get("DG37_THU")); nd, D = nap(); tt = json.loads((F_ / "tom_tat_goi_F.json").read_text(encoding="utf-8")); gg = json.loads((O / "1_du_lieu" / "goi_f" / "tom_tat_goi_f.json").read_text(encoding="utf-8")); mk = hashlib.sha256((O / "1_du_lieu" / "KE_HOACH_GOI_F.md").read_bytes()).hexdigest()[:16]
    assert tt["ma_ke_hoach"] == mk and tt["ma_goi"] == "bd1ea6036a60c50c" and tt["ma_goi_f"] == gg["ma_goi_f"] and tt["ma_nguon"] == gf.ma_tep(MA / "dg37_goi_F.py") and tt["ma_nguon_goi_e"] == gf.ma_tep(MA / "dg37_do_trung.py") and (thu or (tt["canh"], tt["so_huong"]) == (320, 24)), "kết quả thuộc kế hoạch, danh sách hoặc mã khác"
    cu = pd.read_csv(R / "goi_E" / "anh_tu_tao.csv"); assert (cu.goc_vt.values == D["tao_goc"]).all(), "ảnh tự biến dạng khác gói E"
    T, m0 = nguong(nd, D); ds = sorted({T, 7500, T - 1000, T + 1000}); lan = int(os.environ.get("DG37_LAN", LAN)); ra = {"ghi_chu": "Theo kế hoạch gói F. Ngưỡng chính T; các ngưỡng khác chỉ mô tả. Tỉ lệ: [phần trăm, số ảnh hoặc số cặp].", "ma_ke_hoach": mk, "sha256_sscd": tt["sha256_sscd"], "nguong_T": T / 10000, "so_cap_dat_nguong": m0, "dem_cap": json.loads((F_ / "dem_cap.json").read_text(encoding="utf-8"))}
    ra["ty_le"] = {str(t / 10000): ty_le(nd, D, t) for t in ds}; tl, g1 = tn1(nd, D, ds, lan); ra["tn1_ty_le"] = {str(t / 10000): v for t, v in tl.items()}; ra["tn1_muc_tang"] = {str(t / 10000): v for t, v in g1.items()}
    with ProcessPoolExecutor(2) as ex:
        ra["tn3_muc_tang"] = {str(t / 10000): v for t, v in ex.map(muc_tang_tn3, [(t, lan if t == T else min(lan, 2000)) for t in sorted(ds, key=lambda t: t != T)])}
    c, k = ra["ty_le"][str(T / 10000)], ra["tn3_muc_tang"][str(T / 10000)]; xn, sot = c["doi_chieu_goi_e"]["tu_0.8"]["cung_loai_qua"][0], c["tn3"]["lien_quan_co_trong_train_chua_thay"][0]; h = k["chinh"]["TB24"]
    ra["ket_luan"] = {"sscd_dat_yeu_cau": bool(c["cham_sscd"]["bo_A_xoay_va_dich"][0] >= 90 and min(v[0] for v in c["cham_sscd"]["tu_bien_dang"].values()) >= 80), "dong_y_voi_lien_ket_tu_0.8": "đồng ý" if xn >= 90 else "đồng ý với phần lớn" if xn >= 70 else "nhiều liên kết không được xác nhận", "train_chua_thay": "gần như sạch theo cả hai công cụ" if sot <= 5 else "còn sót một phần" if sot <= 20 else "còn sót nhiều", "so_chinh": h["chenh"], "khoang_95_chua_0": bool(h["chenh"][1] <= 0 <= h["chenh"][2]), "khoang_t_chua_0": bool(h["t_hieu_chinh"][1] <= 0 <= h["t_hieu_chinh"][2])}
    (F_ / "ket_qua_goi_F.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print("Ngưỡng", T / 10000, json.dumps(ra["ket_luan"], ensure_ascii=False, indent=1)); print(json.dumps(c, ensure_ascii=False, indent=1)); print({t: (v["chinh"]["TB24"]["chenh"], v["so_lop_tinh_f1"], v["anh_giu"]) for t, v in ra["tn3_muc_tang"].items()}); print({t: v["chung"]["TB4"] for t, v in ra["tn1_muc_tang"].items()})
