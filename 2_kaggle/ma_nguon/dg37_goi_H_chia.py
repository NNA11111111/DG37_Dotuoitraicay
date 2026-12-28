# DG37, goi H - chia du lieu, chay tren may, khong can anh. Khong dung toi cach chia cu.
# H1. Cach chia GOC cua bo A va bo B (thu muc train/ va test/ co san). Moi anh test deu co anh ho hang trong train, nen khong co anh doi chung.
#     5 lan chia doi (r = 0..4): cac cum co anh test duoc ghep doi theo co trong tung nhom (loai qua, nhan) roi tach hai nua T va X nhu Thi nghiem 3, nhung lay HET cac cum du dieu kien.
#     Tap 1 giu anh train cua nua T va cat nua X; tap 2 lam nguoc lai. Hai tap bang nhau ve so anh va so cum trong tung nhom. Moi anh dem cham duoc cham hai lan: co va khong co anh ho hang.
#     Mot anh co the vua nam trong train vua nam trong test (trung tung byte). Khi "co anh ho hang", ban trung do nam trong tap train.
#     Tap "goc": moi TEP cua thu muc train, giu nguyen cac tep lap, nhu nguoi khac van dung.
# H2. Muoi cach chia cua Thi nghiem 3, moi cach chia tach them tap kiem dinh: khoang 10% anh train moi nhom, lay nguyen cum, chi lay cum nam tron trong phan chung cua hai tap train va khong co anh test.
# Chay: python -B dg37_goi_H_chia.py  (duoi mot phut)  ->  1_du_lieu/goi_h/chia_h.npz, cham_h.csv, tom_tat_h.json
import hashlib, json, sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_goi_cd_chia as c3

HAT, SO_DOI, CUM_TO, PHAN_VAL, BO = 20261228, 5, .05, .10, {"A": "sriramr", "B": "swoyam2609"}
_tt = lambda s, muoi: hashlib.sha256(f"{HAT}|{muoi}|{s}".encode()).hexdigest()


def tep_goc(O, nd):
    """Chi so anh cua tung tep trong thu muc train va test cua bo A, bo B (giu tep lap)."""
    vi = {s: i for i, s in enumerate(nd.sha256)}; t = pd.read_csv(O / "3_ket_qua" / "notebook_1" / "bam_ba_bo_cong_khai.csv", dtype=str); t["i"] = t.sha256.map(vi); t = t.dropna(subset=["i"]); t["i"] = t.i.astype(int); te = t.tep.str.contains(r"(?i)(?:^|/)test/"); tr = t.tep.str.contains(r"(?i)(?:^|/)train/")
    ra = {}
    for b, m in BO.items():
        c = (t.bo == m).values; assert (te[c] ^ tr[c]).all(); ra[b] = tuple(np.sort(t.i.values[c & x.values]) for x in (tr, te))
    return ra


def chia_doi(nd, ten, cum, ke, tr, te, bo, r):
    """tr, te: chi so anh KHAC NHAU cua thu muc train, test. Tra ve (tap 1, tap 2, bang anh dem cham, tom tat)."""
    o = (nd.loai + "/" + nd.nhan).values; rng = np.random.default_rng([HAT, 1, ord(bo), r]); co = lambda v, S: np.array([ten[i] in S or not ke[int(ten[i])].isdisjoint(S) for i in v])
    a = pd.Series(cum[tr]).value_counts(); b = pd.Series(cum[te]).value_counts(); goc = np.r_[tr, te]; so_o = pd.Series(o[goc]).groupby(cum[goc]).nunique(); C = pd.DataFrame({"tr": a, "te": b}).fillna(0).astype(int); C["o"] = pd.Series(o[goc]).groupby(cum[goc]).first(); C["don"] = so_o == 1
    chac = co(te, set(ten[tr].tolist())); dk = C[C.don & (C.tr > 0) & C.index.isin(set(cum[te[chac]].tolist()))]; tran = {k: max(CUM_TO * v, 1) for k, v in pd.Series(o[tr]).value_counts().items()}; vua = dk[dk.tr <= dk.o.map(tran)]; s1, s2 = {}, {}
    for k in sorted(set(vua.o)):
        v = vua[vua.o == k].sort_index(); v = v.loc[rng.permutation(v.index.values)[:2 * (len(v) // 2)]]; v = v.iloc[np.lexsort((v.index.values, v.tr.values))]
        for j in range(0, len(v), 2):
            p, q = v.index[j], v.index[j + 1]; p, q = (p, q) if rng.random() < .5 else (q, p); s1[p] = s2[q] = int(min(v.tr[p], v.tr[q]))
    theo = pd.Series(tr).groupby(cum[tr]).agg(list); lay = lambda s: np.concatenate([rng.permutation(np.sort(theo[c]))[:q] for c, q in s.items()]); nen = tr[~np.isin(cum[tr], list(s1) + list(s2))]
    t1, t2 = np.sort(np.r_[nen, lay(s1)]).astype(int), np.sort(np.r_[nen, lay(s2)]).astype(int); L = []
    for muc, s, t in (("T", s1, t1), ("X", s2, t2)):                            # moi cum mot anh, chon theo ma bam trong cac anh co anh ho hang chac chan o tap ben nay
        i = te[np.isin(cum[te], list(s))]; i = i[co(i, set(ten[t].tolist()))]; g = pd.DataFrame({"vt": i, "cum": cum[i], "h": [_tt(x, f"{bo}{r}") for x in nd.sha256.values[i]]}).sort_values("h").drop_duplicates("cum"); S, N = set(t.tolist()), set(ten[t].tolist())
        g["muc"] = muc; g["kieu"] = ["byte" if v in S else "ten" if ten[v] in N else "may_do" for v in g.vt]; L.append(g)
    q = pd.concat(L); q["o"] = o[q.vt.values]; tong, co_ = dk.groupby("o").size(), q.groupby("o").size(); q["trong_so"] = q.o.map(tong / co_); assert q.trong_so.notna().all()
    tt = {"bo": bo, "lan": r, "anh_train_goc": len(tr), "anh_test_goc": len(te), "train_moi_ben": len(t1), "cum_test": int((C.te > 0).sum()), "cum_du_dieu_kien": len(dk), "cum_qua_to": len(dk) - len(vua), "cum_nhieu_nhom": int((~C.don & (C.te > 0)).sum()), "cham": len(q), **{f"cham_{k}": int(v) for k, v in q.kieu.value_counts().items()}}
    return t1, t2, q.sort_values("vt")[["vt", "muc", "kieu", "trong_so"]].reset_index(drop=True), tt


def tach_val(nd, cum, t1, t2, te, k):
    """Tap kiem dinh chung cho hai tap train cua mot cach chia: nguyen cum, chi trong phan chung, khong cum nao co anh test hay co anh o rieng mot tap."""
    o = (nd.loai + "/" + nd.nhan).values; rng = np.random.default_rng([HAT, 2, k]); chung = np.intersect1d(t1, t2); cam = set(cum[te].tolist()) | set(cum[np.setxor1d(t1, t2)].tolist()); d = pd.DataFrame({"i": chung, "cum": cum[chung], "o": o[chung]}); d = d[~d.cum.isin(cam)]
    d = d[d.groupby("cum").o.transform("nunique") == 1]; sl = pd.Series(o[t1]).value_counts(); ra = []
    for g, v in d.groupby("o"):
        can, co = PHAN_VAL * sl[g], 0; m = v.groupby("cum").i.agg(list)
        for c in rng.permutation(np.sort(m.index.values)):
            if co + len(m[c]) <= max(1.1 * can, 1):
                ra += m[c]; co += len(m[c])
            if co >= can:
                break
    return np.sort(np.array(ra, int))


def dung(O):
    nd = pd.read_csv(O / "3_ket_qua" / "notebook_3" / "anh.csv", dtype=str); x = pd.read_csv(O / "3_ket_qua" / "goi_E" / "cap_da_so.csv.gz", usecols=["a", "b", "co", "diem", "phan_chung"]); ten, cum, ke = c3.cum_moi(nd, x); Z3 = np.load(O / "1_du_lieu" / "goi_cd" / "chia_cd.npz"); assert np.array_equal(Z3["cum"], cum); Z, L, T, V = {}, [], [], []
    for b, (tr, te) in tep_goc(O, nd).items():
        Z[f"{b}__goc_train_tep"], Z[f"{b}__goc_test_tep"] = tr.astype(np.int32), te.astype(np.int32)
        for r in range(SO_DOI):
            t1, t2, q, tt = chia_doi(nd, ten, cum, ke, np.unique(tr), np.unique(te), b, r); Z[f"{b}{r}__1"], Z[f"{b}{r}__2"] = t1.astype(np.int32), t2.astype(np.int32); L.append(q.assign(bo=b, lan=r)); T.append(tt)
    for k in range(10):
        t1, t2, te = (Z3[f"{k:02d}__{t}"].astype(int) for t in ("1", "2", "test")); v = tach_val(nd, cum, t1, t2, te, k); Z[f"val__{k:02d}"] = v.astype(np.int32); V.append({"cap": k, "val": len(v), "cum_val": len(set(cum[v])), "nhom_val": len(set((nd.loai + nd.nhan).values[v])), "train_con": len(t1) - len(v)})
    return nd, ten, cum, ke, Z3, Z, pd.concat(L, ignore_index=True)[["bo", "lan", "vt", "muc", "kieu", "trong_so"]], T, V


def kiem(nd, ten, cum, ke, Z3, Z, cham):
    o = (nd.loai + "/" + nd.nhan).values; ok = set(); dem = lambda t: Counter(o[t]); so_cum = lambda t: Counter(a for a, _ in set(zip(o[t], cum[t])))

    def dat(dk, cau):
        if not dk:
            raise AssertionError("KHÔNG ĐẠT: " + cau)
        ok.add(cau)
    for b in BO:
        tr, te = (np.unique(Z[f"{b}__goc_{t}_tep"]) for t in ("train", "test"))
        for r in range(SO_DOI):
            t1, t2, q = Z[f"{b}{r}__1"], Z[f"{b}{r}__2"], cham[(cham.bo == b) & (cham.lan == r)]; C1, C2 = set(cum[t1].tolist()), set(cum[t2].tolist()); chac = lambda i, N: ten[i] in N or not ke[int(ten[i])].isdisjoint(N); N1, N2 = set(ten[t1].tolist()), set(ten[t2].tolist())
            dat(set(t1.tolist()) | set(t2.tolist()) <= set(tr.tolist()) and set(q.vt) <= set(te.tolist()), "H1: ảnh train lấy từ thư mục train, ảnh chấm lấy từ thư mục test"); dat(len(np.unique(t1)) == len(t1) and dem(t1) == dem(t2) and so_cum(t1) == so_cum(t2), "H1: hai tập train bằng nhau về số ảnh và số cụm trong từng nhóm")
            dat(all(chac(i, N1) and cum[i] not in C2 if m == "T" else chac(i, N2) and cum[i] not in C1 for i, m in zip(q.vt, q.muc)), "H1: mỗi ảnh chấm có họ hàng chắc chắn ở một tập và không có ảnh cùng cụm ở tập kia"); dat(pd.Series(cum[q.vt]).is_unique, "H1: mỗi cụm chấm một ảnh")
    for k in range(10):
        t1, t2, te, v = Z3[f"{k:02d}__1"], Z3[f"{k:02d}__2"], Z3[f"{k:02d}__test"], Z[f"val__{k:02d}"]; dat(set(v.tolist()) <= set(t1.tolist()) & set(t2.tolist()), "H2: tập kiểm định nằm trong phần chung của hai tập train"); c1, c2 = (np.setdiff1d(t, v) for t in (t1, t2)); dat(not set(cum[v].tolist()) & (set(cum[te].tolist()) | set(cum[c1].tolist()) | set(cum[c2].tolist())), "H2: tập kiểm định không có ảnh cùng cụm với test hay với phần train còn lại"); dat(dem(c1) == dem(c2) and min(dem(c1).values()) > 0, "H2: hai tập train còn lại vẫn bằng nhau trong từng nhóm, đủ 24 lớp")
    return sorted(ok)


def ma_chia(nd, Z, cham):
    h = hashlib.sha256("".join(nd.sha256).encode()); [h.update(k.encode() + np.asarray(Z[k], "<i4").tobytes()) for k in sorted(Z)]; h.update(cham[["bo", "lan", "vt", "muc", "kieu"]].to_csv(index=False, lineterminator="\n").encode()); return h.hexdigest()[:16]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); O = Path(__file__).resolve().parents[2]; R = O / "1_du_lieu" / "goi_h"; nd, ten, cum, ke, Z3, Z, cham, T, V = dung(O); ok = kiem(nd, ten, cum, ke, Z3, Z, cham); ma = ma_chia(nd, Z, cham); print("mã chia", ma); print(pd.DataFrame(T).to_string(index=False)); print(pd.DataFrame(V).to_string(index=False)); print("\n".join("ĐẠT: " + c for c in ok))
    o = (nd.loai + "/" + nd.nhan).values; print(cham.assign(o=o[cham.vt]).groupby(["bo", "o", "lan"]).size().unstack().to_string())
    if "--ghi" in sys.argv:
        R.mkdir(exist_ok=True); np.savez_compressed(R / "chia_h.npz", **Z); cham.assign(trong_so=cham.trong_so.round(6)).to_csv(R / "cham_h.csv", index=False, lineterminator="\n"); (R / "tom_tat_h.json").write_text(json.dumps({"ma_chia_h": ma, "so_anh": len(nd), "H1": T, "H2": V, "da_kiem": ok}, ensure_ascii=False, indent=1), encoding="utf-8"); print("đã ghi", R)
