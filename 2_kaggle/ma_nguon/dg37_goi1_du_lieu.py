# DG37, Goi 1 - dung du lieu cho thi nghiem bo sung: hop ba bo cong khai A + B + C, khong dung danh sach hay cach chia cua do an sinh vien.
# Phan 1 (nhom "abc"): 2 lan x 5 phan chia ngau nhien. Tu cung mot tap train ngau nhien tao hai tap train bang nhau:
#   "ro"   giu ban sao/anh lien quan cua mot so cum test, cat di cac cum khac;
#   "sach" cat dung nhung cum test do, giu cac cum khac. Hai ben bang nhau ve so anh va so cum trong tung nhom (loai qua, nhan).
# Phan 2 (nhom "A"): 10 phan theo khoi thoi gian cua rieng bo A, ba kieu train:
#   "ban_sao" co ban khac cua anh test; "khac_anh" khong co, nhung con anh chup sat gio; "xa_gio" cach anh test tren 60 giay.
# Dung chung cho notebook 3 va cho ban chay tren may. Can dg37_du_lieu.py nam cung thu muc.
import hashlib, json
from collections import Counter

import numpy as np
import pandas as pd

import dg37_du_lieu as dl

HAT = 20261225               # hat giong duy nhat cua moi cach chia trong Goi 1
SO_LAN, SO_PHAN = 2, 5       # 2 lan x 5 phan = 10 cap chia, moi phan 20% anh lam test
PHAN_CHON = 1 / 3            # ti le cum test co anh lien quan duoc dem cham, bang nhau o moi nhom
CUM_TO = 0.05                # cum chiem hon 5% anh train cua nhom thi luon o lai train ca hai ben, khong dem cham
KHOI, SO_PHAN_A, CACH_GIAY = 5, 10, 60   # bo A: khoi 5 anh chup lien tiep, 10 phan, cach toi thieu 60 giay
LOAI = (("apple", "Apple"), ("banana", "Banana"), ("orange", "Orange"), ("capsicum", "BellPepper"), ("bellpepper", "BellPepper"), ("carrot", "Carrot"), ("cucumber", "Cucumber"), ("mango", "Mango"),
        ("patato", "Potato"), ("potato", "Potato"), ("strawberry", "Strawberry"), ("tamto", "Tomato"), ("tomato", "Tomato"), ("okra", "Okra"), ("bittergroud", "BitterGourd"), ("bittergourd", "BitterGourd"))


def bang_anh(bam):
    """Moi anh khac nhau mot dong. Loai qua va nhan doc tu ten thu muc cua bo cong khai. Bo anh mang hai nhan hoac hai loai."""
    b = bam.copy()
    lop = [t.split("/")[-2].lower() for t in b.tep]
    b["loai"] = [next((v for k, v in LOAI if k in x), None) for x in lop]
    b["nhan"] = ["Rotten" if x.startswith(("rotten", "stale")) else "Fresh" if x.startswith("fresh") else None for x in lop]
    if b.loai.isna().any() or b.nhan.isna().any():
        raise ValueError(f"Thư mục lạ, không đọc được loại quả hoặc nhãn: {sorted(set(np.array(lop)[(b.loai.isna() | b.nhan.isna()).values]))}")
    so = b.groupby("sha256")[["loai", "nhan"]].nunique().max(axis=1)
    xung = set(so.index[so > 1])
    thu_tu = {k: i for i, k in enumerate(dl.BO)}
    nd = b[~b.sha256.isin(xung)].assign(_b=lambda x: x.bo.map(thu_tu)).sort_values(["sha256", "_b", "tep"]).drop_duplicates("sha256")
    nd["cac_bo"] = nd.sha256.map(b.groupby("sha256").bo.agg(lambda x: "+".join(sorted(set(x), key=thu_tu.get))))
    ten = b.groupby("sha256").tep.agg(set).to_dict()
    return nd[["sha256", "loai", "nhan", "bo", "tep", "cac_bo"]].reset_index(drop=True), ten, sorted(xung)


def _tt(s, muoi):
    """Thu tu ngau nhien chi phu thuoc ma bam, khong phu thuoc nhan hay du doan."""
    return hashlib.sha256(f"{HAT}|{muoi}|{s}".encode()).hexdigest()


# ---------- Phan 1: hop A + B + C ----------
def cap_chia(nd, lan, phan):
    """Tra ve (dong train/test cua mot cap chia, thong tin). nd can cot sha256, loai, nhan, cum, cum_ten; chi so 0..n-1."""
    o = (nd.loai + "/" + nd.nhan).values; n = len(nd)
    r0 = np.random.default_rng([HAT, 1, lan]); fold = np.empty(n, int)
    for k in sorted(set(o)):                                   # cung mot lan thi 5 phan khong giao nhau
        i = np.flatnonzero(o == k); fold[r0.permutation(i)] = np.arange(len(i)) % SO_PHAN
    te = fold == phan; rng = np.random.default_rng([HAT, 2, lan, phan])
    c = pd.DataFrame({"cum": nd.cum.values, "o": o, "te": te}); g = c.groupby("cum")
    C = pd.DataFrame({"te": g.te.sum(), "n": g.size(), "o": g.o.first(), "so_o": g.o.nunique()}); C["tr"] = C.n - C.te
    tran = {k: max(CUM_TO * v, 1) for k, v in pd.Series(o[~te]).value_counts().items()}
    don = C.so_o == 1
    doi_chung = C.index[don & (C.te > 0) & (C.tr == 0)]
    lien_quan = C[don & (C.te > 0) & (C.tr > 0)]
    vua = C[don & (C.tr > 0)].copy(); vua = vua[vua.tr <= vua.o.map(tran)]
    T, X, m = [], [], []
    for k in sorted(set(o)):
        v = vua[vua.o == k].sort_index(); u = v.index[v.te > 0]
        t = sorted(rng.permutation(np.array(u, dtype=object))[: int(round(PHAN_CHON * len(u)))], key=lambda x: (-v.tr[x], x))
        con = v.drop(t); con = con.iloc[rng.permutation(len(con))]; tr = con.tr.values.astype(float); dung = np.zeros(len(con), bool)
        for x in t:                                            # ghep moi cum test voi mot cum khac gan bang so anh train
            if dung.all():
                break
            d = np.abs(tr - v.tr[x]); d[dung] = np.inf; j = int(d.argmin()); dung[j] = True
            T.append(x); X.append(con.index[j]); m.append(int(min(v.tr[x], tr[j])))
    sT, sX = dict(zip(T, m)), dict(zip(X, m)); assert not set(T) & set(X)
    theo_cum = pd.Series(np.flatnonzero(~te)).groupby(nd.cum.values[~te]).agg(list)
    lay = lambda s: np.concatenate([rng.permutation(np.sort(theo_cum[x]))[:q] for x, q in s.items()]) if s else np.array([], int)
    nen = np.flatnonzero(~te & ~nd.cum.isin(set(T) | set(X)).values)
    ro, sach = np.r_[nen, lay(sT)].astype(int), np.r_[nen, lay(sX)].astype(int)
    # moi cum mot anh dem cham, chon theo ma bam
    q = nd[te & nd.cum.isin(set(T) | set(doi_chung)).values]; q = q.assign(_t=[_tt(s, f"{lan}{phan}") for s in q.sha256]).sort_values("_t").drop_duplicates("cum").sort_index()
    ten_ro = set(nd.cum_ten.values[ro])
    muc = np.where(q.cum.isin(sT), np.where(q.cum_ten.isin(ten_ro), "cung_anh_goc", "gan_giong"), "khong")
    tong = lien_quan.groupby("o").size(); chon = Counter(C.o[T])
    ts = [1.0 if a == "khong" else tong[b] / chon[b] for a, b in zip(muc, o[q.index])]
    cham = pd.DataFrame({"vt": q.index, "muc": muc, "trong_so": ts})
    tt = {"lan": lan, "phan": phan, "test_ngau_nhien": int(te.sum()), "train_moi_ben": len(ro), "cum_train_ro": int(nd.cum.iloc[ro].nunique()), "cum_train_sach": int(nd.cum.iloc[sach].nunique()), "cum_test_ngau_nhien": int((C.te > 0).sum()),
          "cum_lien_quan": len(lien_quan), "cum_qua_to": int((lien_quan.tr > lien_quan.o.map(tran)).sum()), "cum_nhieu_nhom": int((~don & (C.te > 0)).sum()), "cham_lien_quan": len(T), "cham_doi_chung": len(doi_chung)}
    return {"ro": np.sort(ro), "sach": np.sort(sach), "test": np.flatnonzero(te)}, cham.reset_index(drop=True), tt


# ---------- Phan 2: rieng bo A, theo gio chup ----------
def bang_anh_chup(nd, ten):
    """Cac anh cua bo A: khoa anh chup va gio chup (giay)."""
    a = nd[nd.cac_bo.str.contains("sriramr")].copy()
    a["khoa"] = [next(iter({dl.khoa_ten(t) for t in ten[s]} - {""}), "") for s in a.sha256]
    if not a.khoa.str.startswith("man_hinh/").all():
        raise ValueError("Bộ A có ảnh không đọc được giờ chụp từ tên tệp.")
    a["giay"] = pd.to_datetime(a.khoa.str.replace("man_hinh/", "").str.replace("/", ""), format="%Y%m%d%H%M%S").astype("int64") // 10**9
    if a.giay.max() > 1e10:                                    # tuy phien ban pandas, don vi co the la micro hay nano giay
        a["giay"] = (pd.to_datetime(a.khoa.str.replace("man_hinh/", "").str.replace("/", ""), format="%Y%m%d%H%M%S") - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    a["anh_chup"] = a.loai + "/" + a.nhan + "/" + a.khoa
    return a


def chia_A(nd, a):
    """10 phan. Moi khoi gom 5 anh chup lien tiep cung nhom; moi anh chup lam test dung mot lan."""
    rng = np.random.default_rng([HAT, 3])
    P = a.groupby("anh_chup").agg(giay=("giay", "first"), o=("nhan", "first"), loai=("loai", "first")).reset_index()
    P["o"] = P.loai + "/" + P.o; P = P.sort_values(["o", "giay", "anh_chup"]).reset_index(drop=True)
    P["khoi"] = P.groupby("o").cumcount() // KHOI; P["phan"] = -1
    for k, g in P.groupby("o"):
        P.loc[g.index, "phan"] = (rng.permutation(g.khoi.max() + 1) % SO_PHAN_A)[g.khoi]
    theo = {x: np.sort(v) for x, v in a.groupby("anh_chup").indices.items()}; vt = a.index.values
    theo = {x: vt[i] for x, i in theo.items()}; cum_cua = a.groupby("anh_chup").cum.agg(set)
    ra, thong_tin = [], []
    for f in range(SO_PHAN_A):
        L, dem = {"ban_sao": [], "khac_anh": [], "xa_gio": []}, Counter(); cham = []
        gio_test = {l: g.giay.values for l, g in P[P.phan == f].groupby("loai")}; cum_t = set().union(*cum_cua[P.anh_chup[P.phan == f]])   # ke ca cum cua nhom khac
        for k, g in P.groupby("o"):
            t = g[g.phan == f]; con = g[g.phan != f].copy(); con = con.iloc[rng.permutation(len(con))]
            gt = gio_test[g.loai.iloc[0]]
            gan = np.abs(con.giay.values[:, None] - gt[None]).min(1) <= CACH_GIAY
            xa = ~gan & np.array([not (cum_cua[x] & cum_t) for x in con.anh_chup])
            n = int(xa.sum()); q = len(t)
            if n <= q:
                raise RuntimeError(f"Bộ A, phần {f}, {k}: chỉ còn {n} ảnh chụp cách xa giờ test, không đủ.")
            c3 = list(con.anh_chup[xa]); c2 = list(con.anh_chup)[:n]; giu = c2[: n - q]
            rep = {x: min(theo[x], key=lambda i: _tt(nd.sha256[i], f"A{f}")) for x in t.anh_chup}
            c1_test = np.concatenate([[i for i in theo[x] if i != rep[x]] for x in t.anh_chup]).astype(int)
            du = lambda ds: np.concatenate([theo[x] for x in ds]).astype(int)
            A1 = np.r_[du(giu), c1_test]; A2, A3 = du(c2), du(c3); so = min(map(len, (A1, A2, A3)))
            for ten_, v in (("ban_sao", A1), ("khac_anh", A2), ("xa_gio", A3)):   # bot vai ban cho ba ben bang nhau, moi anh chup van con it nhat mot ban
                khoa = nd_khoa(a, v); thu = rng.permutation(len(v)); dau = pd.Series(khoa[thu]).duplicated().values; bo = set(thu[dau][: len(v) - so]); L[ten_].append(np.array([x for j, x in enumerate(v) if j not in bo]))
            cham += [{"vt": rep[x], "muc": "A", "trong_so": 1.0, "khoi": f"{k}/{b}"} for x, b in zip(t.anh_chup, t.khoi)]
            c2s = set(c2); gk = con.assign(gan=gan); dem.update(test=q, train=n, gan_trong_khac_anh=int(gk.gan[gk.anh_chup.isin(c2s)].sum()))
        ra.append(({k: np.sort(np.concatenate(v)) for k, v in L.items()}, pd.DataFrame(cham)))
        thong_tin.append({"phan": f, "anh_chup_test": dem["test"], "anh_chup_train_moi_ben": dem["train"], "anh_chup_sat_gio_trong_khac_anh": dem["gan_trong_khac_anh"], "anh_train_moi_ben": len(ra[-1][0]["xa_gio"])})
    return P, ra, thong_tin


def nd_khoa(a, v):
    return a.anh_chup.reindex(v).values


# ---------- Dung tat ca va kiem ----------
def dung(nd, ten):
    """Tra ve chia (dict ten tap train -> mang vi tri), cham (bang anh dem cham), thong tin, danh sach dieu da kiem."""
    train, cham, tt = {}, [], {"abc": [], "A": []}
    test = {}
    for lan in range(SO_LAN):
        for phan in range(SO_PHAN):
            d, q, t = cap_chia(nd, lan, phan); k = lan * SO_PHAN + phan
            train[f"abc__{k:02d}__ro"], train[f"abc__{k:02d}__sach"], test[k] = d["ro"], d["sach"], d["test"]
            cham.append(q.assign(nhom="abc", cap=k, khoi="")); tt["abc"].append({"cap": k, **t})
    a = bang_anh_chup(nd, ten); P, ds, ta = chia_A(nd, a)
    for k, (d, q) in enumerate(ds):
        for ten_, v in d.items():
            train[f"A__{k:02d}__{ten_}"] = v
        cham.append(q.assign(nhom="A", cap=k))
    tt["A"] = ta
    cham = pd.concat(cham, ignore_index=True)[["nhom", "cap", "vt", "muc", "trong_so", "khoi"]]; cham["sha256"] = nd.sha256.values[cham.vt]
    return train, test, cham, tt, kiem(nd, train, test, cham, a)


def kiem(nd, train, test, cham, a):
    """Bao loi ngay neu co mot vi pham."""
    ok, cum, o, anh = [], nd.cum.values, (nd.loai + "/" + nd.nhan).values, a.anh_chup.reindex(range(len(nd))).values
    gio = a.giay.reindex(range(len(nd))).values; loai = nd.loai.values

    def dat(dk, cau):
        if not dk:
            raise AssertionError("KHÔNG ĐẠT: " + cau)
        ok.append(cau)

    dem = lambda v, x: pd.Series(x[v]).value_counts().sort_index()
    abc = [(train[f"abc__{k:02d}__ro"], train[f"abc__{k:02d}__sach"], cham[(cham.nhom == "abc") & (cham.cap == k)], test[k]) for k in sorted(test)]
    dat(all(len(set(v)) == len(v) for v in train.values()), "không ảnh nào lặp trong một tập train")
    dat(all(dem(r, o).equals(dem(s, o)) for r, s, _, _ in abc), "phần 1: hai tập train bằng nhau về số ảnh trong từng nhóm (loại quả, nhãn)")
    so_cum = lambda v: pd.DataFrame({"o": o[v], "c": cum[v]}).groupby("o").c.nunique()
    dat(all(so_cum(r).equals(so_cum(s)) for r, s, _, _ in abc), "phần 1: hai tập train bằng nhau về số cụm trong từng nhóm")
    dat(all(not set(r) & set(t) and not set(s) & set(t) and set(q.vt) <= set(t) for r, s, q, t in abc), "phần 1: ảnh train không nằm trong tập test ngẫu nhiên; ảnh đem chấm nằm trong đó")
    dat(all(not set(cum[q.vt]) & set(cum[s]) for _, s, q, _ in abc), "phần 1: train sạch không có ảnh nào cùng cụm với ảnh đem chấm")
    dat(all(set(cum[q.vt[q.muc != "khong"]]) <= set(cum[r]) and not set(cum[q.vt[q.muc == "khong"]]) & set(cum[r]) for r, _, q, _ in abc), "phần 1: ở train rò, đúng các ảnh nhóm liên quan có ảnh cùng cụm, nhóm đối chứng thì không")
    dat(all(q.vt.is_unique and pd.Series(cum[q.vt]).is_unique for _, _, q, _ in abc), "phần 1: mỗi cụm chỉ chấm một ảnh")
    A = [(train[f"A__{k:02d}__ban_sao"], train[f"A__{k:02d}__khac_anh"], train[f"A__{k:02d}__xa_gio"], cham[(cham.nhom == "A") & (cham.cap == k)].vt.values) for k in range(SO_PHAN_A)]
    dat(all(dem(x, o).equals(dem(y, o)) and dem(y, o).equals(dem(z, o)) for x, y, z, _ in A), "phần 2: ba tập train bằng nhau về số ảnh trong từng nhóm")
    so_chup = lambda v: pd.Series(anh[v]).nunique()
    dat(all(so_chup(x) == so_chup(y) == so_chup(z) for x, y, z, _ in A), "phần 2: ba tập train bằng nhau về số ảnh chụp")
    dat(all(set(anh[t]) <= set(anh[x]) and not set(t) & set(x) for x, _, _, t in A), "phần 2: train 'ban_sao' có bản khác của mọi ảnh test, nhưng không có chính ảnh đó")
    dat(all(not set(anh[t]) & set(anh[y]) for _, y, _, t in A), "phần 2: train 'khac_anh' không có bản nào của ảnh test")
    def xa(z, t):
        return all(np.abs(gio[z][loai[z] == l][:, None] - gio[t][loai[t] == l][None]).min() > CACH_GIAY for l in set(loai[t]))
    dat(all(xa(z, t) and not set(cum[z][:]) & set(cum[t]) for _, _, z, t in A), f"phần 2: train 'xa_gio' cách mọi ảnh test cùng loại quả trên {CACH_GIAY} giây và không cùng cụm")
    dat(cham[cham.nhom == "A"].vt.map(lambda i: anh[i]).is_unique, "phần 2: mỗi ảnh chụp của bộ A làm test đúng một lần")
    return ok


def ma_goi(nd, train, cham):
    h = hashlib.sha256()
    h.update(nd[["sha256", "loai", "nhan", "cum", "cum_ten"]].to_csv(index=False, lineterminator="\n").encode())
    for k in sorted(train):
        h.update(k.encode()); h.update(np.asarray(train[k], "<i4").tobytes())
    h.update(cham[["nhom", "cap", "vt", "muc", "khoi"]].to_csv(index=False, lineterminator="\n").encode())
    return h.hexdigest()[:16]
