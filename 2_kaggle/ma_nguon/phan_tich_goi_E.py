# DG37, goi E - tinh ket qua theo 1_du_lieu/KE_HOACH_GOI_E.md. Ma nay viet va thu bang ket qua gia lap TRUOC KHI chay notebook 6.
# Doc 3_ket_qua/goi_E (giai nen dg37_goi_E.zip) va du doan cu cua notebook 4. Khong huan luyen, khong can anh. Ghi 3_ket_qua/goi_E/ket_qua_goi_E.json.
# Chay: python -B phan_tich_goi_E.py [thu muc ket qua goi E]      (duoi mot phut)
import hashlib, json, sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8"); sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dg37_do_trung as dt
import dg37_goi1_phan_tich as pt

O = Path(__file__).resolve().parents[2]; R = O / "3_ket_qua"; DL, KQ = R / "notebook_3", R / "notebook_4"; E_ = Path(sys.argv[1]) if len(sys.argv) > 1 else R / "goi_E"; C5, LAN = pt.CH5, pt.B
nd, y, noi, P, D = pt.doc_ket_qua(DL, KQ); q, yy, X = D["abc"]; cap = sorted(X); Z = np.load(DL / "chia.npz"); x = pd.read_csv(E_ / "cap_da_so.csv.gz"); tao = pd.read_csv(E_ / "anh_tu_tao.csv"); tt = json.loads((E_ / "tom_tat_goi_E.json").read_text(encoding="utf-8")); n = len(nd)
ma_kh = hashlib.sha256((O / "1_du_lieu" / "KE_HOACH_GOI_E.md").read_bytes()).hexdigest()[:16]
assert tt["ma_ke_hoach"] == ma_kh and tt["ma_goi"] == "bd1ea6036a60c50c" and tt["so_anh"] == n and tt["ma_nguon"] == dt.ma_tep(Path(__file__).parent / "dg37_do_trung.py"), "kết quả thuộc kế hoạch, gói dữ liệu hoặc mã khác"
ng = dt.nguong(x, nd); assert ng == tt["nguong"], "ngưỡng tính lại không khớp"
_, nhom = np.unique(nd.cum_ten.values, return_inverse=True); h1 = dt.nua(nd.cum_ten.values)[x.a.values] == 1; L = dt.loai_cap(x, nd); phan = lambda m, k: [round(100 * float(m[k].mean()), 2) if k.any() else None, int(k.sum())]
ra = {"ghi_chu": "Theo kế hoạch gói E. Mức tăng: điểm % Macro-F1, [ước lượng, cận dưới, cận trên 95%]. Tỉ lệ: [phần trăm, số cặp].", "nguong": ng, "so_cap": len(x), "bo_vi_het_gio": tt["bo_vi_het_gio"], "ung_vien": json.loads((E_ / "ung_vien.json").read_text(encoding="utf-8"))}

# ---------- 1. May do dung bao nhieu: chi tinh tren NUA 1, khong dung de dat nguong ----------
that = np.where(x.b.values < n, x.b.values, x.a.values); ten = nd.tep.str.split("/").str[-1]; goc_ = ten.str.startswith("Screen Shot").values; bien = np.where(goc_[x.a.values], that, x.a.values); kieu = ten.str.extract(r"^((?:rotated_by_\d+|translation|vertical_flip|saltandpepper))")[0].fillna("").values[bien]; bo_tao = tao.set_index("vt")
for muc in ("diem", "diem_chat"):
    ok = dt.la_cung_anh(x, ng[muc]); tu = L["tu_tao"] & h1; bt = bo_tao.bo.reindex(x.b.values).values; uv = bo_tao.ung_vien_co_goc.reindex(x.b.values).fillna(0).values == 1
    ra["may_do|" + muc] = {"bat_duoc_bo_A": {k or "?": phan(ok, L["bo_A_cung_anh"] & h1 & (kieu == k)) for k in sorted(set(kieu[L["bo_A_cung_anh"]]))}, "bat_duoc_bo_A_xoay_va_dich": phan(ok, L["bo_A_cung_anh"] & h1 & np.isin(kieu, [f"rotated_by_{g}" for g in (15, 30, 45, 60, 75)] + ["translation"])),
        "bat_duoc_tu_tao": {b: {"chi_buoc_so": phan(ok, tu & (bt == b)), "tron_quy_trinh": phan(ok & uv, tu & (bt == b))} for b in "BC"}, "nham_khac_loai_qua": phan(ok, L["khac_loai"] & h1), "nham_xa_gio": phan(ok, L["xa_gio"] & h1), "chup_sat_gio_duoc_coi_la_cung_anh": phan(ok, L["gan_gio"])}

# ---------- 2. Lien ket theo ma bam: bao nhieu duoc xac nhan ----------
nh, lo = nd.nhan.values, nd.loai.values; tb = x.b.values < n; a_, b_ = x.a.values, np.minimum(x.b.values, n - 1); bam = ((x.co.values & 4) > 0) & tb; ok = dt.la_cung_anh(x, ng["diem"]); cl, cn = lo[a_] == lo[b_], nh[a_] == nh[b_]
ra["lien_ket_ma_bam_duoc_xac_nhan"] = {"tat_ca": phan(ok, bam), "cung_loai_cung_nhan": phan(ok, bam & cl & cn), "cung_loai_khac_nhan": phan(ok, bam & cl & ~cn), "khac_loai_qua": phan(ok, bam & ~cl)}


def rut(bang, hat=pt.HAT + 9):
    """bang[ten][cap] = (vi tri, du doan (n, 5), trong so). Rut lai cum cu va cap chia, nhu so chinh. Moi cap chia nhan ma tran mot lan cho moi bang nen nhanh."""
    ten_, ma = np.unique(nd.cum.values, return_inverse=True); C = len(ten_); rng = np.random.default_rng(hat); TEN = list(bang); M, S = [], np.zeros((len(TEN), LAN + 1, len(cap), 5), np.float32)
    for k in cap:
        u = np.unique(np.concatenate([ma[bang[t][k][0]] for t in TEN])); o = np.zeros((len(u), len(TEN), 30), np.float32)
        for i, t in enumerate(TEN):
            vt, du_, w = bang[t][k]; np.add.at(o[:, i], np.searchsorted(u, ma[vt]), pt.bang_dem(y[vt], du_, np.asarray(w, float)).reshape(len(vt), -1))
        M.append((u, o.reshape(len(u), -1)))
    for a in range(0, LAN + 1, 500):
        m = min(500, LAN + 1 - a); W = np.bincount((rng.integers(0, C, (m, C)) + np.arange(m)[:, None] * C).ravel(), minlength=m * C).reshape(m, C).astype(np.float32)
        if a == 0:
            W[0] = 1
        for c_, (u, o) in enumerate(M):
            S[:, a:a + m, c_] = pt.f1((W[:, u] @ o).reshape(m, len(TEN), 5, 6)).transpose(1, 0, 2)
    return {t: pt.gop_cap(S[i]) for i, t in enumerate(TEN)}


gon = lambda v: {"TB4": pt.tom(v[:, :4].mean(1)), **{c: pt.tom(v[:, i]) for i, c in enumerate(C5)}}; du = lambda b, k, vt: np.stack([P["abc", k, b, c][noi[vt]] for c in C5], 1)

# ---------- 3. Train sach con sot bao nhieu, va muc tang tren anh da kiem ----------
bang = {}; so = {}
for muc in ("diem", "diem_chat"):
    ok = dt.la_cung_anh(x, ng[muc]) & tb; ke = defaultdict(set)
    for u, v in zip(nhom[a_[ok]], nhom[b_[ok]]):
        if u != v:
            ke[u].add(v); ke[v].add(u)
    dem = defaultdict(list)
    for k in cap:
        g = q[q.cap == k]; vt, w, lq = g.vt.values, g.trong_so.values, (g.muc != "khong").values; gn = (g.muc == "gan_giong").values; T = {b: set(nhom[Z[f"abc__{k:02d}__{b}"]]) for b in ("ro", "sach")}; co = {b: np.array([u in T[b] or not ke[u].isdisjoint(T[b]) for u in nhom[vt]]) for b in T}; m = dt.anh_guong(nd, Z, k); cm = {b: np.array([u in T[b] or not ke[u].isdisjoint(T[b]) for u in nhom[m]]) for b in T}
        hai = T["ro"] | T["sach"]
        for t, v in (("lien_quan_xac_nhan_trong_train_ro", co["ro"][lq]), ("chi_gan_giong_xac_nhan_trong_train_ro", co["ro"][gn]), ("lien_quan_con_sot_trong_train_sach", co["sach"][lq]), ("doi_chung_co_trong_train_ro", co["ro"][~lq]), ("doi_chung_co_trong_train_sach", co["sach"][~lq])):
            dem[t].append(v)
        dem["test_ngau_nhien_co_lien_quan"].append(np.array([u in hai or not ke[u].isdisjoint(hai) for u in nhom[Z[f"test__{k:02d}"].astype(int)]]))
        giu = {"tat_ca": np.ones(len(vt), bool), "khong_sot": ~co["sach"] & (lq | ~co["ro"]), "da_kiem": np.where(lq, co["ro"] & ~co["sach"], ~co["ro"] & ~co["sach"])}
        for t, s in giu.items():
            for b in ("ro", "sach"):
                e = du(b, k, vt); bang.setdefault(f"{muc}|{t}|chung|{b}", {})[k] = (vt, e, w * s); bang.setdefault(f"{muc}|{t}|lien_quan|{b}", {})[k] = (vt, e, (lq & s) * 1.0); bang.setdefault(f"{muc}|{t}|doi_chung|{b}", {})[k] = (vt, e, (~lq & s) * 1.0)
        s = cm["sach"] & ~cm["ro"]
        for b in ("ro", "sach"):
            bang.setdefault(f"{muc}|nguoc|{b}", {})[k] = (m, du(b, k, m), s * 1.0)
        dem["anh_nguoc_dung_duoc"].append(s)
    so[muc] = {t: [round(100 * float(np.concatenate(v).mean()), 2), int(sum(map(len, v)))] for t, v in dem.items()}; ra["ti_le|" + muc] = so[muc]
    cha = np.arange(nhom.max() + 1)

    def goc(u):
        while cha[u] != u:
            cha[u] = cha[cha[u]]; u = cha[u]
        return u
    for u, v in zip(nhom[a_[ok & cl]], nhom[b_[ok & cl]]):                 # cum moi: ten tep + cap da xac nhan, chi noi trong cung loai qua
        cha[goc(u)] = goc(v)
    cm_ = np.array([goc(u) for u in nhom]); t_ = pd.DataFrame({"c": cm_, "nh": nh}); g = t_.groupby("c"); ra["cum_moi|" + muc] = {"so_cum": int(g.ngroups), "lon_nhat": int(g.size().max()), "cum_hai_nhan": int((g.nh.nunique() > 1).sum()), "anh_trong_cum_hai_nhan": int(g.size()[g.nh.nunique() > 1].sum())}
G = rut(bang)
for muc in ("diem", "diem_chat"):
    ra["muc_tang|" + muc] = {t: {a: gon(G[f"{muc}|{t}|{a}|ro"] - G[f"{muc}|{t}|{a}|sach"]) for a in ("chung", "lien_quan", "doi_chung")} for t in ("tat_ca", "khong_sot", "da_kiem")}; ra["muc_tang|" + muc]["nguoc_da_kiem"] = gon(G[f"{muc}|nguoc|sach"] - G[f"{muc}|nguoc|ro"])
goc_ = ra["muc_tang|diem"]["tat_ca"]["chung"]["TB4"][0]; assert abs(goc_ - .6375) < 1e-3, goc_                      # khong loc gi thi phai ra dung so chinh cua bai

# ---------- 4. Doi chieu voi 300 cap da xem bang mat ----------
k_ = pd.read_csv(O / "1_du_lieu" / "soat_cap_khoa.csv", dtype=str, keep_default_na=False); vt = pd.Series(np.arange(n), index=nd.sha256); a, b = vt[k_.sha256_a].values, vt[k_.sha256_b].values; s = pd.Series(dt.la_cung_anh(x, ng["diem"]), index=pd.MultiIndex.from_arrays([x.a, x.b])); k_["may"] = s.reindex(pd.MultiIndex.from_arrays([np.minimum(a, b), np.maximum(a, b)])).values
ra["ba_tram_cap"] = {g: [int((v.may == True).sum()), int(v.may.notna().sum())] for g, v in k_.groupby(k_.nhom + "|" + k_.muc)}

# ---------- 5. Ket luan theo bang da khoa ----------
md = ra["may_do|diem"]; bat = min(v["tron_quy_trinh"][0] for v in md["bat_duoc_tu_tao"].values()); sot = ra["ti_le|diem"]["lien_quan_con_sot_trong_train_sach"][0]
ra["ket_luan"] = {"may_do_du_tot": bool(md["bat_duoc_bo_A_xoay_va_dich"][0] >= 90 and bat >= 80), "bat_duoc_tron_quy_trinh_thap_nhat": bat, "train_sach": "gần như sạch theo máy dò" if sot <= 5 else "còn sót một phần" if sot <= 20 else "còn sót nhiều"}
(E_ / "ket_qua_goi_E.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(ra, ensure_ascii=False, indent=0))
