# DG37, goi C+D - chia du lieu, chay tren may, khong can anh. Dung cum MOI lay tu goi E (khong dung cum ma bam cu).
#   Lien quan CHAC CHAN: cung nhom ten tep, hoac nhom ten co cap diem >= 0,8 trong cung loai qua (noi mot buoc).
#   Lien quan CO THE:    cung cum = noi bac cau moi nhom ten co cap diem >= 0,5 trong cung loai qua.
# 10 cap chia (2 lan x 5 phan). Trong moi cap, chon 2/3 so cum "du dieu kien" (co anh test, va anh test do co anh lien quan chac chan o train), ghep doi theo co, tach hai nua:
#   train 1 giu anh lien quan cua nua T va cat nua X; train 2 lam nguoc lai. Hai train bang nhau ve so anh va so cum trong tung nhom (loai qua, nhan).
# Anh dem cham: moi cum mot anh. Nua T: train 1 da thay anh lien quan, train 2 thi chua. Nua X: nguoc lai. Doi chung: cum nam tron trong test.
# Chay: python -B dg37_goi_cd_chia.py     (vai chuc giay). Ghi 1_du_lieu/goi_cd/chia_cd.npz, cham_cd.csv, tom_tat_cd.json
import hashlib, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HAT, SO_LAN, SO_PHAN, PHAN_CHON, CUM_TO, CHAC, CO_THE, PHU = 20261227, 2, 5, 2 / 3, 0.05, 0.8, 0.5, 0.35


def cum_moi(nd, x):
    """nd: anh.csv cua notebook 3. x: cap_da_so cua goi E. Tra ve (nhom ten, cum, ke[nhom ten] = cac nhom ten lien quan chac chan)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n = len(nd); x = x[(x.b < n) & (x.phan_chung >= PHU) & (x.diem >= CO_THE)]; a, b = x.a.values, x.b.values; cl = nd.loai.values[a] == nd.loai.values[b]; a, b, d = a[cl], b[cl], x.diem.values[cl]
    _, ten = np.unique(nd.cum_ten.values, return_inverse=True); G = ten.max() + 1; _, l = connected_components(coo_matrix((np.ones(len(a)), (ten[a], ten[b])), shape=(G, G)), directed=False); ke = defaultdict(set)
    for u, v in zip(ten[a[d >= CHAC]], ten[b[d >= CHAC]]):
        if u != v:
            ke[int(u)].add(int(v)); ke[int(v)].add(int(u))
    return ten, l[ten], ke


def _tt(s, muoi):
    return hashlib.sha256(f"{HAT}|{muoi}|{s}".encode()).hexdigest()


def mot_cap(nd, ten, cum, ke, lan, phan):
    o = (nd.loai + "/" + nd.nhan).values; n = len(nd); r0 = np.random.default_rng([HAT, 1, lan]); fold = np.empty(n, int)
    for k in sorted(set(o)):
        i = np.flatnonzero(o == k); fold[r0.permutation(i)] = np.arange(len(i)) % SO_PHAN
    te = fold == phan; rng = np.random.default_rng([HAT, 2, lan, phan]); co = lambda S: np.array([u in S or not ke[u].isdisjoint(S) for u in ten.tolist()])
    C = pd.DataFrame({"cum": cum, "o": o, "te": te}).groupby("cum").agg(te=("te", "sum"), n=("te", "size"), o=("o", "first"), so_o=("o", "nunique")); C["tr"] = C.n - C.te; don = C.so_o == 1
    tran = {k: max(CUM_TO * v, 1) for k, v in pd.Series(o[~te]).value_counts().items()}; chac = te & co(set(ten[~te].tolist())); dk = C[don & C.index.isin(set(cum[chac]))]; vua = dk[dk.tr <= dk.o.map(tran)]
    s1, s2 = {}, {}                                                      # cum -> so anh train duoc giu (hai cum mot doi giu bang nhau)
    for k in sorted(set(o)):
        v = vua[vua.o == k].sort_index(); m = 2 * int(PHAN_CHON * len(v) / 2); v = v.loc[rng.permutation(v.index.values)[:m]]; v = v.iloc[np.lexsort((v.index.values, v.tr.values))]       # xep theo co roi ghep hai cum canh nhau
        for j in range(0, m, 2):
            p, q = v.index[j], v.index[j + 1]; p, q = (p, q) if rng.random() < .5 else (q, p); s1[p] = s2[q] = int(min(v.tr[p], v.tr[q]))
    theo = pd.Series(np.flatnonzero(~te)).groupby(cum[~te]).agg(list); lay = lambda s: np.concatenate([rng.permutation(np.sort(theo[c]))[:q] for c, q in s.items()]); nen = np.flatnonzero(~te & ~np.isin(cum, list(s1) + list(s2)))
    t1, t2 = np.sort(np.r_[nen, lay(s1)]).astype(int), np.sort(np.r_[nen, lay(s2)]).astype(int); c1, c2 = co(set(ten[t1].tolist())), co(set(ten[t2].tolist())); L = []
    for muc, ds, chon in (("T", set(s1), c1), ("X", set(s2), c2), ("khong", set(C.index[don & (C.tr == 0)]), np.ones(n, bool))):       # moi cum mot anh, chon theo ma bam trong cac anh co anh lien quan chac chan
        i = np.flatnonzero(te & np.isin(cum, list(ds)) & chon); g = pd.DataFrame({"vt": i, "cum": cum[i], "h": [_tt(s, f"{lan}{phan}") for s in nd.sha256.values[i]]}).sort_values("h").drop_duplicates("cum"); L.append(g.assign(muc=muc))
    q = pd.concat(L); q["o"] = o[q.vt]; tong, co_ = dk.groupby("o").size(), q[q.muc != "khong"].groupby("o").size(); q["trong_so"] = np.where(q.muc == "khong", 1.0, q.o.map(tong / co_)); assert q.trong_so.notna().all()
    co_ten = {"T": set(ten[t1].tolist()), "X": set(ten[t2].tolist())}; q["cung_ten"] = [int(m != "khong" and ten[v] in co_ten[m]) for m, v in zip(q.muc, q.vt)]
    tt = {"lan": lan, "phan": phan, "test": int(te.sum()), "train_moi_ben": len(t1), "cum_train": [int(len(set(cum[t1]))), int(len(set(cum[t2])))], "test_co_lien_quan_chac_chan": round(100 * float(chac[te].mean()), 2), "cum_test": int((C.te > 0).sum()), "cum_du_dieu_kien": len(dk), "cum_qua_to": len(dk) - len(vua), "cum_chi_co_the": int((don & (C.te > 0) & (C.tr > 0)).sum() - len(dk)), "cum_nhieu_nhom": int((~don & (C.te > 0)).sum()),
          "mat_vi_cat_bot": len(s1) + len(s2) - int((q.muc != "khong").sum()), **{f"cham_{k}": int(v) for k, v in q.muc.value_counts().items()}}
    return t1, t2, np.flatnonzero(te), q.sort_values("vt")[["vt", "muc", "trong_so", "cung_ten"]].reset_index(drop=True), tt


def kiem(nd, ten, cum, ke, x, Z, cham):
    o = (nd.loai + "/" + nd.nhan).values; dem = lambda v: Counter(o[v]); bam = (x.co.values & 4) > 0; bam = x[bam & (x.b.values < len(nd))]; kb = defaultdict(set); ok = []
    for u, v in zip(ten[bam.a.values].tolist(), ten[bam.b.values].tolist()):
        kb[u].add(v); kb[v].add(u)

    def dat(dk, cau):
        if not dk:
            raise AssertionError("KHÔNG ĐẠT: " + cau)
        ok.append(cau)
    nghi = []
    for k in range(SO_LAN * SO_PHAN):
        t1, t2, te, q = Z[f"{k:02d}__1"], Z[f"{k:02d}__2"], Z[f"{k:02d}__test"], cham[cham.cap == k]; vt = {m: q.vt.values[q.muc == m] for m in ("T", "X", "khong")}; C1, C2 = set(cum[t1]), set(cum[t2]); N1, N2 = set(ten[t1].tolist()), set(ten[t2].tolist()); chac = lambda i, N: ten[i] in N or not ke[int(ten[i])].isdisjoint(N)
        dat(len(set(t1)) == len(t1) and len(set(t2)) == len(t2) and not (set(t1) | set(t2)) & set(te) and set(q.vt) <= set(te), "không ảnh nào lặp; ảnh train không nằm trong test; ảnh đem chấm nằm trong test")
        dat(dem(t1) == dem(t2), "hai tập train bằng nhau về số ảnh trong từng nhóm (loại quả, nhãn)"); so_cum = lambda t: Counter(a for a, _ in set(zip(o[t], cum[t]))); dat(so_cum(t1) == so_cum(t2), "hai tập train bằng nhau về số cụm trong từng nhóm")
        dat(all(chac(i, N1) and cum[i] not in C2 for i in vt["T"]) and all(chac(i, N2) and cum[i] not in C1 for i in vt["X"]), "ảnh liên quan: train bên kia không có ảnh nào cùng cụm, train bên này có ảnh liên quan chắc chắn"); dat(all(cum[i] not in C1 and cum[i] not in C2 for i in vt["khong"]), "đối chứng: không tập train nào có ảnh cùng cụm")
        dat(pd.Series(cum[q.vt]).is_unique, "mỗi cụm chỉ chấm một ảnh"); nghi.append(np.array([not kb[int(ten[i])].isdisjoint(N2 if m == "T" else N1 if m == "X" else N1 | N2) for i, m in zip(q.vt, q.muc)]))
    return sorted(set(ok)), np.concatenate(nghi)


def dung(goi, cap):
    nd = pd.read_csv(Path(goi) / "anh.csv", dtype=str); x = pd.read_csv(cap, usecols=["a", "b", "co", "diem", "phan_chung"]); ten, cum, ke = cum_moi(nd, x); Z, L, T = {}, [], []
    for lan in range(SO_LAN):
        for phan in range(SO_PHAN):
            k = lan * SO_PHAN + phan; t1, t2, te, q, tt = mot_cap(nd, ten, cum, ke, lan, phan); Z[f"{k:02d}__1"], Z[f"{k:02d}__2"], Z[f"{k:02d}__test"] = (v.astype(np.int32) for v in (t1, t2, te)); L.append(q.assign(cap=k)); T.append({"cap": k, **tt})
    cham = pd.concat(L, ignore_index=True)[["cap", "vt", "muc", "trong_so", "cung_ten"]]; ok, nghi = kiem(nd, ten, cum, ke, x, Z, cham); cham["con_nghi_ma_bam"] = nghi.astype(int); cham["trong_so"] = cham.trong_so.round(6)
    return nd, ten, cum, Z, cham, T, ok


def ma_chia(nd, cum, Z, cham):
    h = hashlib.sha256("".join(nd.sha256).encode()); h.update(np.asarray(cum, "<i4").tobytes())
    for k in sorted(Z):
        h.update(k.encode()); h.update(np.asarray(Z[k], "<i4").tobytes())
    h.update(cham[["cap", "vt", "muc", "cung_ten"]].to_csv(index=False, lineterminator="\n").encode()); return h.hexdigest()[:16]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); O = Path(__file__).resolve().parents[2]; R = O / "1_du_lieu" / "goi_cd"; R.mkdir(exist_ok=True); nd, ten, cum, Z, cham, T, ok = dung(O / "3_ket_qua" / "notebook_3", O / "3_ket_qua" / "goi_E" / "cap_da_so.csv.gz"); ma = ma_chia(nd, cum, Z, cham)
    np.savez_compressed(R / "chia_cd.npz", cum=cum.astype(np.int32), ten=ten.astype(np.int32), **Z); cham.to_csv(R / "cham_cd.csv", index=False, lineterminator="\n"); s = pd.Series(cum).value_counts()
    (R / "tom_tat_cd.json").write_text(json.dumps({"ma_chia": ma, "so_anh": len(nd), "so_cum": int(len(s)), "cum_lon_nhat": int(s.iloc[0]), "cap": T, "da_kiem": ok}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("mã chia", ma, "| số cụm", len(s), "| lớn nhất", int(s.iloc[0])); print(pd.DataFrame(T).to_string(index=False)); o = (nd.loai + "/" + nd.nhan).values
    b = cham.assign(o=o[cham.vt], lq=np.where(cham.muc == "khong", "doi_chung", "lien_quan")).groupby(["o", "cap", "lq"]).size().unstack(fill_value=0); print("\nSố ảnh đem chấm mỗi lần chia, nhỏ nhất và trung bình theo nhóm:"); print(b.groupby("o").agg(["min", "mean"]).round(1).to_string())
    print("\ntrọng số ảnh liên quan:", cham[cham.muc != "khong"].trong_so.describe().round(2).to_dict()); print("cùng tên trong ảnh liên quan: %.3f | còn cặp mã băm nghi ngờ: liên quan %.3f, đối chứng %.3f" % (cham[cham.muc != "khong"].cung_ten.mean(), cham[cham.muc != "khong"].con_nghi_ma_bam.mean(), cham[cham.muc == "khong"].con_nghi_ma_bam.mean())); print("\n".join("ĐẠT: " + c for c in ok))
