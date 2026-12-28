# DG37, goi G - tinh ket qua theo 1_du_lieu/KE_HOACH_GOI_G.md. Viet va thu bang du doan gia lap TRUOC KHI chay notebook 9.
# Doc 3_ket_qua/goi_G (giai nen dg37_goi_G.zip) va du doan cu cua notebook 4, notebook 7. Khong huan luyen, khong can anh. Ghi 3_ket_qua/goi_G/ket_qua_goi_G.json
# Chay: python -B phan_tich_goi_G.py [thu muc ket qua goi G]      (khoang ba phut; cac phan chay song song)
import hashlib, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.dont_write_bytecode = True; MA = Path(__file__).resolve().parent; sys.path.insert(0, str(MA))
import dg37_goi1_phan_tich as pt
import dg37_goi_G as gg
import phan_tich_goi_cd as pc

O = MA.parents[1]; R = O / "3_ket_qua"; LAN = int(os.environ.get("DG37_LAN", 10000)); C5 = pt.CH5; R18, CNX, MB = "r18_24_tc", "cnx_24_tc", "mbv2_24_tc"


def doc(F_, thu=False):
    """D[phan, cap, cau hinh, train] = {'doan': lop du doan tren phan test, epoch: ...}. Chi dung phan co du muoi cach chia."""
    D, H = {}, []
    for f in sorted(Path(F_).glob("G*/metrics.json")):
        h = json.loads(f.read_text(encoding="utf-8"))["cau_hinh"]; z = np.load(f.parent / "du_doan.npz"); D[h["phan"], h["cap"], h["cau_hinh"], h["train"]] = {"doan": z["doan"].astype(int), **{int(t[-2:]): z[t].astype(int) for t in z.files if t.startswith("doan_ep")}}; H.append(h)
    can = {p: [x for x in gg.ds_luot(gg.SO_CAP) if x[0] == p] for p in ("G1", "G2", "G3", "G4")}; du = [p for p, v in can.items() if all(x in D for x in v)]
    if not thu:
        mk = hashlib.sha256((O / "1_du_lieu" / "KE_HOACH_GOI_G.md").read_bytes()).hexdigest()[:16]; assert H and all(h["ma_ke_hoach"] == mk and h["ma_goi"] == "bd1ea6036a60c50c" and h["ma_chia"] == "5758812ea28d52e7" and h["ma_nguon"] == gg.cd.ma_tep(MA / "dg37_goi_G.py") and h["epochs"] == 15 and h["batch"] == 32 for h in H), "kết quả thuộc kế hoạch, cách chia hoặc mã khác"
    return D, du, len(H)


# ================= a. diem thong thuong do thang, thi nghiem 1 =================
def phan_a(F_, thu):
    D, du, _ = doc(F_, thu)
    if "G1" not in du:
        return None
    nd, y, noi, P, X_ = pt.doc_ket_qua(R / "notebook_3", R / "notebook_4"); q = X_["abc"][0]; T = np.load(R / "notebook_3" / "chia.npz"); cum = nd.cum.values; ten, ma = np.unique(cum, return_inverse=True); C = len(ten); cap = list(range(10)); n = len(nd); pr = lambda b, k, vt: np.stack([P["abc", k, b, c][noi[vt]] for c in C5], 1); B = {}

    def them(t, k, vt, x, w):
        B.setdefault(t, {})[k] = (vt, x, np.asarray(w, float))
    for k in cap:
        v = T[f"test__{k:02d}"].astype(int); c = cum[v]; ro, sa, tr = (set(cum[z]) for z in (T[f"abc__{k:02d}__ro"], T[f"abc__{k:02d}__sach"], np.setdiff1d(np.arange(n), v))); i_ro, i_sa, i_tr = (np.array([z in s for z in c]) for s in (ro, sa, tr)); chi_sa = i_sa & ~i_ro; mot = ~pd.Series(c).duplicated().values; one = np.ones(len(v))
        xo = np.stack([D["G1", k, z.replace(" ", "__"), "thuong"]["doan"] for z in C5], 1); assert len(xo) == len(v); xg = np.where(chi_sa[:, None], pr("sach", k, v), pr("ro", k, v))
        g = q[q.cap == k]; vt, w, lq = g.vt.values.astype(int), g.trong_so.values, (g.muc != "khong").values; cho = np.full(n, -1); cho[v] = np.arange(len(v)); assert (cho[vt] >= 0).all(); xc = xo[cho[vt]]
        them("anh", k, v, xo, one); them("cum", k, v, xo, mot); them("cham", k, vt, xc, w); them("lq", k, vt, xc, lq); them("dc", k, vt, xc, ~lq); them("khong_ho_hang", k, v, xo, ~i_tr); them("ghep_anh", k, v, xg, one); them("ghep_cum", k, v, xg, mot)
        for b in ("ro", "sach"):
            x = pr(b, k, vt); them("cham_" + b, k, vt, x, w); them("lq_" + b, k, vt, x, lq); them("dc_" + b, k, vt, x, ~lq)
    rng = np.random.default_rng(pt.HAT + 9); M, S = {}, {t: np.zeros((LAN + 1, len(cap), 30), np.float32) for t in B}            # rut cum chung cho moi dai luong, nhu kiem_gop_y_v4.py
    for t, theo in B.items():
        for j, k in enumerate(cap):
            vt, x, w = theo[k]; u, z = np.unique(ma[vt], return_inverse=True); o = np.zeros((len(u), 30), np.float32); np.add.at(o, z, pt.bang_dem(y[vt], x, w).reshape(len(vt), -1)); M[t, j] = u, o
    for a in range(0, LAN + 1, 500):
        s = min(500, LAN + 1 - a); W = rng.multinomial(C, np.full(C, 1 / C), size=s).astype(np.float32)
        if a == 0:
            W[0] = 1
        for (t, j), (u, o) in M.items():
            S[t][a:a + s, j] = W[:, u] @ o
    f0 = {t: pt.f1(s.reshape(LAN + 1, len(cap), 5, 6)) for t, s in S.items()}; G = {t: pt.gop_cap(v) for t, v in f0.items()}; gon = lambda v: {"TB4": pt.tom(v[:, :4].mean(1)), **{c: pt.tom(v[:, i]) for i, c in enumerate(C5)}}; delta = G["cham_ro"] - G["cham_sach"]; d_ = G["cham"] - G["cham_sach"]
    ra = {"so_anh_train_thuong": [int(n - len(T[f"test__{k:02d}"])) for k in cap], "phan_tram_test_co_ho_hang": round(float(np.mean([100 * (1 - B["khong_ho_hang"][k][2].mean()) for k in cap])), 2), "diem": {t: [round(float(v), 3) for v in (G[t][0, :4].mean(), *G[t][0])] for t in G}, "thu_tu_cot_diem": ["TB4", *C5],
          "do_thang": {"G": gon(G["anh"] - G["cham_sach"]), "R": gon(G["anh"] - G["cum"]), "M": gon(G["cum"] - G["cham"]), "Delta_thuong": gon(d_), "Delta_thuong_o_anh_lien_quan": gon(G["lq"] - G["lq_sach"]), "Delta_thuong_o_doi_chung": gon(G["dc"] - G["dc_sach"]), "xoa_khoi_test": gon(G["anh"] - G["khong_ho_hang"]), "xoa_tru_Delta": gon(G["anh"] - G["khong_ho_hang"] - delta), "xoa_tru_Delta_thuong": gon(G["anh"] - G["khong_ho_hang"] - d_)},
          "ghep": {"G": gon(G["ghep_anh"] - G["cham_sach"]), "R": gon(G["ghep_anh"] - G["ghep_cum"]), "M": gon(G["ghep_cum"] - G["cham_ro"]), "Delta": gon(delta)}, "SO_CHINH_do_thang_tru_ghep": gon(G["anh"] - G["ghep_anh"]), "do_thang_tru_ghep_tung_cap_TB4": [round(float(v), 3) for v in (f0["anh"][0] - f0["ghep_anh"][0])[:, :4].mean(1)]}
    m = ra["SO_CHINH_do_thang_tru_ghep"]["TB4"]; ra["ket_luan"] = "cách ghép cho kết quả gần như đo thẳng" if -.5 < m[1] and m[2] < .5 else "cách ghép chưa đủ chính xác"; return ra


# ================= b, c. mang nhe, hat giong, epoch: dung y ham cua goi C+D, chi thay du doan =================
def lay_cd(D, thay, lan):
    """Chay pc.tinh voi du doan thay vao cho 'r18_24_tc' va 'cnx_24_tc'. thay = {cho: (phan, cau hinh, epoch hoac 'doan')} hoac None (giu du doan cu)."""
    nd, cum, Z, cham, _ = pc.nap(); P, cap, _ = pc.doc(R / "goi_cd"); assert len(cap) == 10
    for cho, v in thay.items():
        if v:
            P.update({(k, cho, b): D[v[0], k, v[1], b][v[2]] for k in cap for b in (1, 2)})
    return pc.tinh(nd, cum, Z, cham, P, cap, lan)


def viec_cd(v):
    F_, thu, thay, lan = v; D, _, _ = doc(F_, thu); return lay_cd(D, thay, lan)


def rut_gon(r, cho):
    m = r["muc_tang"]; return {"diem_co_va_khong_co": r["diem"][f"chinh|{cho}"], "diem_o_anh_lien_quan": r["diem"][f"lien_quan|{cho}"], "muc_tang": m["chinh"][cho], "muc_tang_o_anh_lien_quan": m["lien_quan"][cho]["chenh"], "gop_ve_tuoi_hong": {"diem": r["diem"][f"chinh|{cho}|do_tuoi"], "muc_tang": m["chinh"][cho + "|do_tuoi"]["chenh"]}, "doi_chung_train1_tru_train2": m["doi_chung_train1_tru_train2"][cho]["chenh"], "chi_cung_ten": m["chi_cung_ten"][cho]["chenh"], "phan_tram_loi_mat_di": r["phan_tram_loi_mat_di"][cho], "diem_thuong_ghep": r["diem_thuong"][cho]}


def diem_tung_cap(P, cham, nd, Z, cap):
    """Macro-F1 cua tung cap chia khi co / khong co anh lien quan, 22 lop, tinh thang tung buoc (de so thu hang)."""
    y = pc.cd.nhan_lop(nd, 24); lop = sorted(set.intersection(*[set(y[cham.vt[cham.cap == k]]) for k in cap])); o = []
    for k in cap:
        g = cham[cham.cap == k]; j = np.searchsorted(Z[f"{k:02d}__test"], g.vt.values); assert (Z[f"{k:02d}__test"][j] == g.vt.values).all(); m, w, Y = g.muc.values, g.trong_so.values.astype(float), y[g.vt.values]; a, b = P[k, 1][j], P[k, 2][j]; dc = m == "khong"; h = []
        for s in (np.where(m == "X", b, a), np.where(m == "X", a, b)):
            yy, pp, ww = np.r_[Y[~dc], Y[dc], Y[dc]], np.r_[s[~dc], a[dc], b[dc]], np.r_[w[~dc], np.full(2 * dc.sum(), .5)]; h.append(100 * np.mean([2 * ww[(yy == c) & (pp == c)].sum() / (ww[yy == c].sum() + ww[pp == c].sum()) for c in lop]))
        o.append(h)
    return np.array(o)


def thu_hang(D):
    nd, cum, Z, cham, _ = pc.nap(); P, cap, _ = pc.doc(R / "goi_cd"); X = {"ResNet18": diem_tung_cap({(k, b): P[k, R18, b] for k in cap for b in (1, 2)}, cham, nd, Z, cap), "ConvNeXt-Tiny": diem_tung_cap({(k, b): P[k, CNX, b] for k in cap for b in (1, 2)}, cham, nd, Z, cap), "MobileNetV2": diem_tung_cap({(k, b): D["G3", k, MB, b]["doan"] for k in cap for b in (1, 2)}, cham, nd, Z, cap)}
    ra = {"diem_trung_binh_co_khong": {t: [round(float(z), 3) for z in v.mean(0)] for t, v in X.items()}, "tung_cap_mang": {}}
    for a, b in (("ConvNeXt-Tiny", "ResNet18"), ("ConvNeXt-Tiny", "MobileNetV2"), ("ResNet18", "MobileNetV2")):
        d = X[a] - X[b]; ra["tung_cap_mang"][f"{a} tru {b}"] = {"co_anh_lien_quan": [round(float(d[:, 0].mean()), 3), int((d[:, 0] > 0).sum())], "khong_co": [round(float(d[:, 1].mean()), 3), int((d[:, 1] > 0).sum())], "so_cap_chia_dao_thu_tu": int((np.sign(d[:, 0]) != np.sign(d[:, 1])).sum()), "dao_theo_diem_trung_binh": bool(d[:, 0].mean() * d[:, 1].mean() < 0), "b_co_tru_a_khong_co": [round(float((X[b][:, 0] - X[a][:, 1]).mean()), 3), int((X[b][:, 0] > X[a][:, 1]).sum())]}
    ra["ghi_chu"] = "[hiệu trung bình, số cách chia trên 10 mà mạng đứng trước cao hơn]; dòng cuối: mạng đứng sau có ảnh liên quan so với mạng đứng trước không có."; return ra


# ================= d. thi nghiem 3, cach chia thong thuong =================
def phan_d(F_, thu):
    D, du, _ = doc(F_, thu)
    if "G2" not in du:
        return None
    nd, cum, Z, cham, _ = pc.nap(); P, cap, _ = pc.doc(R / "goi_cd"); y = pc.cd.nhan_lop(nd, 24); lop = sorted(set.intersection(*[set(y[cham.vt[cham.cap == k]]) for k in cap])); _, ma = np.unique(cum, return_inverse=True); C = ma.max() + 1; rng = np.random.default_rng(pc.HAT); sach = diem_tung_cap({(k, b): P[k, R18, b] for k in cap for b in (1, 2)}, cham, nd, Z, cap)[:, 1]; H = {t: np.zeros((LAN + 1, 10), np.float32) for t in ("anh", "ghep", "sach", "xoa")}; B = {}
    for k in cap:
        te = Z[f"{k:02d}__test"].astype(int); al = np.arange(len(te)); c1, c2, ct = (set(cum[v].tolist()) for v in (Z[f"{k:02d}__1"], Z[f"{k:02d}__2"], np.setdiff1d(np.arange(len(nd)), te))); a, b, o = (np.array([v in s for v in cum[te].tolist()]) for s in (c1, c2, ct)); x = D["G2", k, R18, "thuong"]["doan"]; h = np.where(a == b, .5, 0.); w1, w2 = np.where(a & ~b, 1., h), np.where(b & ~a, 1., h); one = np.ones(len(te))
        g = cham[cham.cap == k]; j = np.searchsorted(te, g.vt.values); m, w = g.muc.values, g.trong_so.values.astype(float); dc = m == "khong"; s = np.where(m == "X", P[k, R18, 1][j], P[k, R18, 2][j]); jl, jd = j[~dc], j[dc]
        B[k] = ma[te], {"anh": pc.bang(y[te], [(al, x, one)], 24), "ghep": pc.bang(y[te], [(al, P[k, R18, 1], w1), (al, P[k, R18, 2], w2)], 24), "xoa": pc.bang(y[te], [(al[~o], x[~o], one[~o])], 24), "sach": pc.bang(y[te], [(jl, s[~dc], w[~dc]), (jd, P[k, R18, 1][jd], .5 * np.ones(dc.sum())), (jd, P[k, R18, 2][jd], .5 * np.ones(dc.sum()))], 24)}
    for a0 in range(0, LAN + 1, 1000):
        s = min(1000, LAN + 1 - a0); W = np.bincount((rng.integers(0, C, (s, C)) + np.arange(s)[:, None] * C).ravel(), minlength=s * C).reshape(s, C).astype(np.float32)
        if a0 == 0:
            W[0] = 1
        for i, k in enumerate(cap):
            Wk = W[:, B[k][0]].T
            for t, M in B[k][1].items():
                H[t][a0:a0 + s, i] = pc.macro((M.T @ Wk).T, np.array(lop))
    assert np.abs(H["sach"][0] - sach).max() < .01; gon = lambda v: pt.tom(pt.gop_cap(v[:, :, None])[:, 0]); return {"diem": {t: round(float(v[0].mean()), 3) for t, v in H.items()}, "tong_do_lech_do_thang": gon(H["anh"] - H["sach"]), "tong_do_lech_ghep": gon(H["ghep"] - H["sach"]), "do_thang_tru_ghep": gon(H["anh"] - H["ghep"]), "xoa_khoi_test_do_thang": gon(H["anh"] - H["xoa"])}


def lam(v):
    return {"a": lambda: phan_a(*v[1]), "d": lambda: phan_d(*v[1]), "cd": lambda: viec_cd(v[1])}[v[0]]()


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); thu = bool(os.environ.get("DG37_THU")); F_ = str(Path(sys.argv[1]) if len(sys.argv) > 1 else R / "goi_G"); D, du, n = doc(F_, thu); print(n, "lượt; phần đủ mười cách chia:", du); V = {"a": ("a", (F_, thu)), "d": ("d", (F_, thu))}; EP = [e for e in gg.EPOCH_LUU if e < 15]; ngan = min(LAN, 2000)
    co = lambda p, c, e: (p, c, e) if p in du else None
    if {"G3", "G4"} & set(du):
        V["chinh"] = ("cd", (F_, thu, {R18: co("G3", MB, "doan"), CNX: co("G4", R18, "doan")}, LAN)); V |= {f"ep{e}": ("cd", (F_, thu, {R18: co("G3", MB, e), CNX: co("G4", R18, e)}, ngan)) for e in EP}
    if "G4" in du:
        V["hai_hat"] = ("cd", (F_, thu, {CNX: co("G4", R18, "doan")}, LAN))
    with ProcessPoolExecutor(3) as ex:
        KQ = dict(zip(V, ex.map(lam, V.values())))
    ra = {"ghi_chu": "Theo kế hoạch gói G. Điểm % Macro-F1, [ước lượng, cận dưới, cận trên 95%].", "ma_ke_hoach": hashlib.sha256((O / "1_du_lieu" / "KE_HOACH_GOI_G.md").read_bytes()).hexdigest()[:16], "so_luot": n, "phan_du": du, "a_diem_thong_thuong_tn1": KQ["a"], "d_diem_thong_thuong_tn3": KQ["d"]}
    if "G3" in du:
        ra["b_mobilenetv2"] = {**rut_gon(KQ["chinh"], R18), "so_lop_tinh_f1": KQ["chinh"]["so_lop_tinh_f1"]}; m = ra["b_mobilenetv2"]["muc_tang"]; ra["b_mobilenetv2"]["ket_luan"] = ("mạng nhẹ cũng bị ảnh hưởng" + ("" if m["t_hieu_chinh"][1] > 0 else ", nhưng khoảng thận trọng còn chứa 0")) if m["chenh"][1] > 0 else "chưa thấy ảnh hưởng ở mạng nhẹ"; ra["b_thu_hang"] = thu_hang(D)
    if "G4" in du:
        h = KQ["hai_hat"]["muc_tang"]["chinh"]; d1, d2 = np.array(h[R18]["tung_cap"]), np.array(h[CNX]["tung_cap"]); ra["c_hat_giong"] = {"hat_giong_moi": rut_gon(KQ["chinh"], CNX), "muc_tang_hat_cu": h[R18]["chenh"], "muc_tang_hat_moi": h[CNX]["chenh"], "trung_binh_hai_hat": h["TB24"], "hieu_hai_hat": round(float((d2 - d1).mean()), 3), "do_lech_chuan_do_hat_giong": round(float((d2 - d1).std(ddof=1) / 2 ** .5), 3), "do_lech_chuan_giua_cac_cach_chia": [round(float(d.std(ddof=1)), 3) for d in (d1, d2)]}
    if "chinh" in KQ:
        ra["c_theo_epoch"] = {str(e): {t: {"muc_tang": r["muc_tang"]["chinh"][c]["chenh"], "diem": r["diem"][f"chinh|{c}"], "loi_mat_di": r["phan_tram_loi_mat_di"][c]["mat_di"]} for t, c, p in (("MobileNetV2", R18, "G3"), ("ResNet18 hạt mới", CNX, "G4")) if p in du} for e in (*EP, 15) for r in [KQ["chinh" if e == 15 else f"ep{e}"]]}
    (Path(F_) / "ket_qua_goi_G.json").write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8"); print(json.dumps(ra, ensure_ascii=False, indent=1))
