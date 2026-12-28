# DG37 - dung lai du lieu: bam anh, doi chieu nguon, gom cum anh trung, tao hai cach chia.
# Dung chung cho notebook Kaggle dg37-1-du-lieu va cho ban chay thu tren may.
import csv, hashlib, io, json, os, re, unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

BO = {  # ten ngan -> duong dan tren Kaggle
    "sriramr": "sriramr/fruits-fresh-and-rotten-for-classification",
    "swoyam2609": "swoyam2609/fresh-and-stale-classification",
    "muhriddin": "muhriddinmuxiddinov/fruits-and-vegetables-dataset",
}
DUOI_ANH = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
HAT_GIONG = 20261224          # hat giong duy nhat cua cach chia
NGUONG = [(5, 8), (4, 6), (3, 4)]  # (pHash, dHash); dung nguong dau tien khong bi "dinh chum"
CUM_LON_NHAT = 0.05           # cum lon nhat duoc chiem toi da 5% so noi dung, neu hon thi siet nguong
PHAN_TEST = 0.60              # phan noi dung khong vao train: 60% test, 40% val
CUM_VAO_TRAIN = 0.20          # cum lon hon 20% chi tieu test cua nhom (loai, nhan) thi luon vao train
TAP = ("train", "val", "test")


# ---------- 1. Tim bo du lieu va bam anh ----------
def tim_thu_muc(goc, ten, sau=4, bo_qua=()):
    """Tim thu muc mang dung ten bo, khong phu thuoc cach Kaggle dat duong dan."""
    hang = [(str(goc), 0)]
    while hang:
        d, s = hang.pop(0)
        try:
            with os.scandir(d) as it:
                con = sorted(x.name for x in it if x.is_dir())
        except OSError:
            continue
        if ten in con:
            return Path(d) / ten
        if s + 1 < sau:
            hang += [(os.path.join(d, x), s + 1) for x in con if x not in bo_qua]
    return None


def tim_tep(goc, ten, bo_qua=(), sau=7):
    goc = Path(goc)
    for d, con, tep in os.walk(goc):
        if len(Path(d).relative_to(goc).parts) >= sau:
            con[:] = []
        con[:] = sorted(c for c in con if c not in bo_qua)
        if ten in tep:
            return Path(d) / ten
    return None


def liet_ke_anh(goc):
    ra = []
    for d, con, tep in os.walk(goc):
        con.sort()
        ra += [Path(d) / t for t in sorted(tep) if Path(t).suffix.lower() in DUOI_ANH]
    return ra


def sha256_tep(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def chay_luong(ham, viec, nhan, luong=None, moi=8192):
    luong = luong or min(8, (os.cpu_count() or 2) * 2)
    ra = []
    with ThreadPoolExecutor(luong) as ex:
        for i in range(0, len(viec), moi):
            ra += ex.map(ham, viec[i:i + moi])
            print(f"  {nhan}: {len(ra):,}/{len(viec):,}", flush=True)
    return ra


def bam_bo(ten, goc):
    P = liet_ke_anh(goc)
    H = chay_luong(sha256_tep, P, ten)
    return pd.DataFrame({"bo": ten, "tep": [p.relative_to(goc).as_posix() for p in P], "sha256": H})


# ---------- 2. pHash, dHash (giu dung cach tinh cua nhom) ----------
_u = np.arange(8, dtype=np.float32)[:, None]
_x = np.arange(32, dtype=np.float32)[None, :]
_dct = np.cos(np.pi * (_x + 0.5) * _u / 32).astype(np.float32) * np.float32(np.sqrt(2 / 32))
_dct[0] /= np.float32(np.sqrt(2))
_LZ = Image.Resampling.LANCZOS


def _so(bits):
    return int.from_bytes(np.packbits(bits.reshape(-1)).tobytes(), "big")


def _ph(lon):
    c = (_dct @ lon @ _dct.T).reshape(-1)
    b = c > np.median(c[1:])
    b[0] = False
    return _so(b)


def _dh(nho):
    return _so(nho[:, 1:] > nho[:, :-1])


def bam_8_huong(xam):
    """Ma bam cua 8 huong: goc, lat ngang, roi xoay 90/180/270 do va ban lat cua tung goc.
    Chi thu nho 3 lan roi xoay ma tran nho, nhanh hon xoay anh goc 8 lan."""
    lon = np.asarray(xam.resize((32, 32), _LZ), dtype=np.float32)
    ngang = np.asarray(xam.resize((9, 8), _LZ))
    doc = np.asarray(xam.resize((8, 9), _LZ))
    ra = []
    for k in range(4):
        a, s = np.rot90(lon, k), np.rot90(ngang if k % 2 == 0 else doc, k)
        ra += [(_ph(a), _dh(s)), (_ph(a[:, ::-1]), _dh(s[:, ::-1]))]
    return ra


def doc_bam_anh(p):
    try:
        with Image.open(p) as im:
            return bam_8_huong(ImageOps.exif_transpose(im).convert("L"))
    except Exception as e:  # anh hong: bao lai, khong dung ca notebook
        return f"{type(e).__name__}: {e}"


def bien_the_tu_ma_bam(ph, dh):
    """Uoc tinh ma bam cua ban lat ngang, lat doc, xoay 180 do chi tu ma bam goc (khi khong co anh)."""
    n = len(ph)
    P = np.unpackbits(ph.astype(">u8").view(np.uint8).reshape(n, 8), axis=1).reshape(n, 8, 8)
    D = np.unpackbits(dh.astype(">u8").view(np.uint8).reshape(n, 8), axis=1).reshape(n, 8, 8)
    le = (np.arange(8) % 2).astype(np.uint8)
    ra = []
    for ngang, doc in ((0, 0), (1, 0), (1, 1), (0, 1)):
        p, d = P.copy(), D.copy()
        if ngang:
            p ^= le[None, None, :]
            d = 1 - d[:, :, ::-1]
        if doc:
            p ^= le[None, :, None]
            d = d[:, ::-1, :]
        p[:, 0, 0] = 0
        g = lambda b: np.packbits(b.reshape(n, 64), axis=1).view(">u8").reshape(n).astype(np.uint64)
        ra.append(np.stack([g(p), g(np.ascontiguousarray(d))], 1))
    return np.stack(ra, 1)  # (n, 4, 2)


_bang = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dem_bit(v):
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(v)
    return _bang[v.view(np.uint8).reshape(*v.shape, 8)].sum(-1, dtype=np.uint8)


def cap_gan_giong(A, B=None, p_max=5, d_max=8):
    """A: (n, so huong, 2) uint64. B: (m, 2) hoac None (so A voi chinh no). Tra ve i, j, d_pHash, d_dHash, huong."""
    tu_so = B is None
    B = A[:, 0, :] if tu_so else B
    bp, bd = np.ascontiguousarray(B[:, 0]), np.ascontiguousarray(B[:, 1])

    def viec(a):
        ra = []
        for h in range(A.shape[1]):
            q = np.ascontiguousarray(A[a:a + 256, h, 0])
            K = dem_bit(q[:, None] ^ bp[None, :])
            i, j = np.nonzero(K <= p_max)
            if tu_so:
                m = i + a < j
                i, j = i[m], j[m]
            d = dem_bit(np.ascontiguousarray(A[a + i, h, 1]) ^ bd[j])
            m = d <= d_max
            ra.append(np.stack([a + i[m], j[m], K[i[m], j[m]], d[m], np.full(m.sum(), h)], 1).astype(np.int64))
        return np.concatenate(ra)

    with ThreadPoolExecutor(os.cpu_count() or 2) as ex:
        ra = list(ex.map(viec, range(0, len(A), 256)))
    ra = pd.DataFrame(np.concatenate(ra) if ra else np.zeros((0, 5), int), columns=["i", "j", "dp", "dd", "huong"])
    return ra.sort_values(["i", "j", "dp", "dd", "huong"]).drop_duplicates(["i", "j"]).reset_index(drop=True)


# ---------- 3. Doc ten tep: anh bien doi va anh cung lan chup ----------
_TIEN_TO = re.compile(r"^(?:rotated_by_\d+_|translation_|vertical_flip_|horizontal_flip_|saltandpepper_|copy of )+")
_CHUP = re.compile(r"screen[\W_]*shot[\W_]+(20\d{2})[\W_]+(\d{2})[\W_]+(\d{2})[\W_]+(?:at[\W_]+)?"
                   r"(\d{1,2})[\W_]+(\d{2})[\W_]+(\d{2})[\W_]+([ap]m)")
_MAY = re.compile(r"(?<![a-z0-9])(?:img|dsc|pxl)[_-](20\d{6})[_-](\d{6})(?!\d)")
_ROBO = re.compile(r"^(.+)_(?:jpg|jpeg|png|webp)\.rf\.[0-9a-z]+\.\w+$")
_NHAN_BAN = re.compile(r"^(.+)\.(?:jpg|jpeg|png)_\d+_\d+\.\w+$")


def khoa_ten(ten):
    """Khoa cua anh goc suy tu ten tep; rong neu ten khong noi gi (vi du 'freshApple (12).jpg')."""
    t = _TIEN_TO.sub("", unicodedata.normalize("NFC", ten.split("/")[-1]).casefold())
    m = _CHUP.search(t)
    if m:
        n, th, ng, g, p, s, b = m.groups()
        return f"man_hinh/{n}{th}{ng}/{int(g) % 12 + 12 * (b == 'pm'):02d}{p}{s}"
    m = _MAY.search(t)
    if m:
        return f"may_anh/{m[1]}/{m[2]}"
    m = _ROBO.match(t)
    if m:
        return f"roboflow/{m[1]}"
    m = _NHAN_BAN.match(t)
    if m:
        return f"nhan_ban/{m[1]}"
    return ""


# ---------- 4. Gom cum ----------
class Hop:
    def __init__(self, n):
        self.p = list(range(n))

    def goc(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def noi(self, a, b):
        a, b = self.goc(a), self.goc(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)

    def nhan(self):
        return np.array([self.goc(i) for i in range(len(self.p))])


def gom_cum(noi_dung, ten_theo_sha, cap):
    """noi_dung: bang moi dong mot SHA-256 (cot sha256, loai, nhan). ten_theo_sha: sha -> tap ten tep.
    Tra ve noi_dung co them cum_ten (SHA + ten) va cum (them gan giong), bang do nhay, nguong da dung."""
    nd = noi_dung.reset_index(drop=True).copy()
    h, dau = Hop(len(nd)), {}
    for i, (s, loai) in enumerate(zip(nd.sha256, nd.loai)):
        for k in sorted({khoa_ten(t) for t in ten_theo_sha[s]} - {""}):
            h.noi(i, dau.setdefault((loai, k), i))
    nd["cum_ten"] = h.nhan()
    goc = list(h.p)
    do_nhay, chon, nhan_chon = [], None, None
    for p, d in [(6, 8)] + NGUONG + [(0, 0)]:
        h.p = list(goc)
        c = cap[(cap.dp <= p) & (cap.dd <= d)]
        for i, j in zip(c.i.tolist(), c.j.tolist()):
            h.noi(i, j)
        n = h.nhan()
        k = Counter(n.tolist())
        hai = pd.Series(nd.nhan.values).groupby(n).nunique()
        do_nhay.append({"phash": p, "dhash": d, "so_canh": len(c), "so_cum": len(k), "cum_1_anh": sum(v == 1 for v in k.values()),
                        "cum_lon_nhat": max(k.values()), "ti_le_cum_lon_nhat": max(k.values()) / len(nd), "cum_hai_nhan": int((hai > 1).sum())})
        if (p, d) in NGUONG and chon is None and max(k.values()) <= CUM_LON_NHAT * len(nd):
            chon, nhan_chon = (p, d), n
    if chon is None:
        raise RuntimeError("Mọi ngưỡng đều dính thành một cụm quá lớn. Xem bảng độ nhạy:\n" + pd.DataFrame(do_nhay).to_string())
    # ten cum on dinh: 12 ky tu dau cua SHA nho nhat trong cum
    for cot, nhan in (("cum_ten", nd.cum_ten.values), ("cum", nhan_chon)):
        nho = pd.Series(nd.sha256.values).groupby(nhan).min()
        nd[cot] = [nho[x][:12] for x in nhan]
    return nd, pd.DataFrame(do_nhay), chon


# ---------- 5. Hai cach chia ----------
def chia(tep, nd):
    """tep: moi dong mot tep cua nhom trong tap co nguon (archive_path, sha256, loai, nhan, tap_goc).
    nd: ket qua gom_cum. Tra ve bang chia (cach, tap, archive_path, ...) va bang test chung."""
    rng = np.random.default_rng(HAT_GIONG)
    tep = tep.merge(nd[["sha256", "cum", "cum_ten"]], on="sha256", validate="m:1").sort_values(["sha256", "archive_path"]).reset_index(drop=True)
    tep["o"] = tep.loai + "/" + tep.nhan
    n1 = tep.drop_duplicates("sha256").set_index("sha256")
    trong_test_goc = set(tep.sha256[tep.tap_goc == "test"])
    K = n1.o.value_counts()
    tg = tep[tep.tap_goc == "train"]
    F, C = tg.o.value_counts(), tg.drop_duplicates("sha256").o.value_counts()
    con = {o: int(K[o] - C.get(o, 0)) for o in K.index}      # so noi dung duoc phep roi khoi train
    chi_test = {o: int(round(PHAN_TEST * con[o])) for o in con}
    dem = {c: Counter(g) for c, g in n1.groupby("cum").o}    # cum -> so noi dung tung o
    chinh = {c: max(sorted(v), key=lambda o: v[o]) for c, v in dem.items()}
    # Cum lon luon o train, nhung chi gop dung nhung anh no da gop vao train goc; phan du khong dung o cach chia sach.
    # Neu khong, vai cum lon chiem het train sach (Ot chuong hong: 15 cum so voi 275) va diem lech vi kem da dang chu khong vi anh trung.
    lon = {c for c, v in dem.items() if sum(v.values()) > max(CUM_VAO_TRAIN * max(chi_test[chinh[c]], 1), 1)}
    trong_train_goc = set(tg.sha256)
    bo = {s for s, c in zip(n1.index, n1.cum) if c in lon and s not in trong_train_goc}
    for o, v in Counter(n1.o[sorted(bo)]).items():
        con[o] -= v
    chi_test = {o: int(round(PHAN_TEST * con[o])) for o in con}
    cham = {n1.cum[s] for s in trong_test_goc}
    gan = {}

    def nhan_cum(ds, tap, tran):
        """Lay lan luot cac cum da xao, dung khi du chi tieu; khong o nao vuot phan duoc roi train."""
        da = Counter()
        for c in ds:
            o, v = chinh[c], dem[c]
            if c in gan or c in lon:
                continue
            if da[o] + v[o] > tran[o] or any(v[x] > con[x] for x in v):
                continue
            gan[c] = tap
            da[o] += v[o]
            for x in v:
                con[x] -= v[x]

    ds = np.array(sorted(dem))
    nhan_cum([c for c in rng.permutation(ds) if c in cham], "test", chi_test)
    nhan_cum(list(rng.permutation(ds)), "val", dict(con))
    tep["tap_sach"] = ["bo" if s in bo else gan.get(c, "train") for s, c in zip(tep.sha256, tep.cum)]

    # train sach: cung so noi dung va cung so tep voi train goc trong tung o (loai, nhan)
    giu, canh_bao, bo_goc = [], [], []
    for o in sorted(K.index):
        kho = tep[(tep.o == o) & (tep.tap_sach == "train")]
        f, c = int(F.get(o, 0)), int(C.get(o, 0))
        sha = rng.permutation(np.array(sorted(kho.sha256.unique())))[:c]
        k = kho[kho.sha256.isin(set(sha))].sample(frac=1, random_state=rng.integers(2**31))
        mot = k.drop_duplicates("sha256").index
        them = [i for i in k.index if i not in set(mot)][: max(f - len(mot), 0)]
        giu += list(mot) + them
        dat = len(mot) + len(them)
        if dat < f:  # thieu ban sao: bot dung so tep do o train goc de hai ben van bang nhau
            canh_bao.append(f"{o}: train sạch chỉ có {dat} tệp, train gốc có {f}; đã bớt {f - dat} tệp ở train gốc cho bằng nhau")
            t = tep[(tep.o == o) & (tep.tap_goc == "train")]
            sao = t[t.duplicated("sha256")].index
            du = list(rng.permutation(sao)) + list(rng.permutation(t.index.difference(sao)))
            bo_goc += du[: f - dat]
    giu, bo_goc = set(giu), set(bo_goc)

    cot = ["archive_path", "sha256", "loai", "nhan", "cum", "cum_ten"]
    goc = tep.assign(cach="goc", tap=tep.tap_goc)[lambda t: ~t.index.isin(bo_goc)]
    sach = tep.assign(cach="sach", tap=tep.tap_sach)[lambda t: t.tap.isin(["val", "test"]) | t.index.isin(giu)]
    bang = pd.concat([goc, sach])[["cach", "tap"] + cot].sort_values(["cach", "tap", "sha256", "archive_path"]).reset_index(drop=True)

    # do da dang cua hai train: bao neu mot o co qua it cum ben sach
    so_cum = bang[bang.tap == "train"].groupby(["cach", "loai", "nhan"]).cum.nunique()
    for o in sorted(K.index):
        a, b = (int(so_cum.get((k, *o.split("/")), 0)) for k in ("goc", "sach"))
        if b < 0.8 * a:
            canh_bao.append(f"{o}: train sạch có {b} cụm, train gốc có {a}; ảnh train sạch kém đa dạng hơn ở nhóm này")
    if bo:
        canh_bao.append(f"{len(bo):,} ảnh thừa của {len(lon):,} cụm lớn không dùng ở cách chia sạch, để cụm lớn không lấn train")

    # test chung: noi dung nam trong test goc VA trong test sach
    tc = tep[(tep.tap_goc == "test") & (tep.tap_sach == "test")]
    so = tc.sha256.value_counts()
    tc = tc.drop_duplicates("sha256")[["sha256", "loai", "nhan", "cum", "cum_ten"]].copy()
    tc["so_tep_test_goc"] = tc.sha256.map(so)
    tg = bang[(bang.cach == "goc") & (bang.tap == "train")]
    S, T, U = set(tg.sha256), set(tg.cum_ten), set(tg.cum)
    tc["ro_ri_train_goc"] = ["trung_byte" if s in S else "cung_anh_goc" if t in T else "gan_giong" if c in U else "khong"
                             for s, t, c in zip(tc.sha256, tc.cum_ten, tc.cum)]
    # moi cum mot anh dai dien: thu tu bam cua (hat giong + sha) nen khong phu thuoc nhan hay du doan
    thu_tu = [hashlib.sha256(f"{HAT_GIONG}{s}".encode()).hexdigest() for s in tc.sha256]
    tc = tc.assign(_t=thu_tu).sort_values("_t")
    tc["dai_dien"] = ~tc.duplicated("cum")
    return bang, tc.drop(columns="_t").sort_values("sha256").reset_index(drop=True), canh_bao


def kiem_tra_chia(bang, chung, nd, cap, nguong):
    """Bao loi ngay neu co mot vi pham. Tra ve danh sach cac dieu da kiem."""
    ok = []

    def dat(dk, cau):
        if not dk:
            raise AssertionError("KHÔNG ĐẠT: " + cau)
        ok.append(cau)

    s = bang[bang.cach == "sach"]
    dat((s.groupby("cum").tap.nunique() == 1).all(), "cách chia sạch: không cụm nào nằm ở hai tập")
    dat((s.groupby("cum_ten").tap.nunique() == 1).all(), "cách chia sạch: không nhóm ảnh cùng gốc nào nằm ở hai tập")
    dat((s.groupby("sha256").tap.nunique() == 1).all(), "cách chia sạch: không ảnh trùng từng byte nào nằm ở hai tập")
    tap = s.drop_duplicates("sha256").set_index("sha256").tap
    c = cap[(cap.dp <= nguong[0]) & (cap.dd <= nguong[1])]
    a, b = nd.sha256.values[c.i.values], nd.sha256.values[c.j.values]
    ta, tb = tap.reindex(a).values, tap.reindex(b).values
    co = pd.notna(ta) & pd.notna(tb)
    dat((ta[co] == tb[co]).all(), f"cách chia sạch: không cặp ảnh gần giống nào (pHash ≤ {nguong[0]}, dHash ≤ {nguong[1]}) nằm ở hai tập")
    dat((bang.groupby("sha256").nhan.nunique() == 1).all(), "không ảnh nào mang hai nhãn")
    dat(not bang.duplicated(["cach", "archive_path"]).any(), "mỗi tệp xuất hiện tối đa một lần trong mỗi cách chia")
    d = lambda k: bang[(bang.cach == k) & (bang.tap == "train")]
    g, h = d("goc"), d("sach")
    dat((g.groupby(["loai", "nhan"]).size().sort_index().equals(h.groupby(["loai", "nhan"]).size().sort_index())),
        f"hai tập train có số tệp bằng nhau trong từng nhóm (loại quả, nhãn): {len(g):,} tệp mỗi bên")
    a, b = g.groupby(["loai", "nhan"]).cum.nunique(), h.groupby(["loai", "nhan"]).cum.nunique()
    dat((b.reindex(a.index).fillna(0) >= 0.5 * a).all(), "train sạch không nhóm nào có số cụm dưới một nửa train gốc")
    T = set(chung.sha256)
    for k in ("goc", "sach"):
        b = bang[bang.cach == k]
        dat(T <= set(b.sha256[b.tap == "test"]), f"test chung nằm trọn trong test của cách chia {'gốc' if k == 'goc' else 'sạch'}")
    dat(not set(chung.cum) & set(h.cum), "test chung không có cụm nào trong train sạch")
    dat(not set(chung.cum) & set(s.cum[s.tap == "val"]), "test chung không có cụm nào trong val sạch")
    dat(chung.dai_dien.sum() == chung.cum.nunique(), "mỗi cụm của test chung có đúng một ảnh đại diện")
    return ok


def bang_kich_thuoc(bang):
    g = bang.groupby(["cach", "tap"])
    r = pd.DataFrame({"so_tep": g.size(), "so_noi_dung": g.sha256.nunique(), "so_cum": g.cum.nunique(),
                      "tuoi": g.nhan.apply(lambda x: (x == "Fresh").sum()), "hong": g.nhan.apply(lambda x: (x == "Rotten").sum())})
    return r.reset_index()


def bang_loai(bang):
    return bang.groupby(["loai", "nhan", "cach", "tap"]).agg(so_tep=("sha256", "size"), so_noi_dung=("sha256", "nunique"),
                                                          so_cum=("cum", "nunique")).reset_index()


# ---------- 6. Cac bang mo ta ----------
def bang_tung_cap(tap_sha):
    """tap_sha: ten bo -> Series SHA-256 cua tung tep. So noi dung chung giua tung cap bo."""
    ten, ra = list(tap_sha), []
    for i, a in enumerate(ten):
        for b in ten[i:]:
            A, B = set(tap_sha[a]), set(tap_sha[b])
            c = A & B
            ra.append({"bo_a": a, "bo_b": b, "noi_dung_a": len(A), "noi_dung_b": len(B), "noi_dung_chung": len(c),
                       "phan_tram_cua_a": 100 * len(c) / max(len(A), 1), "phan_tram_cua_b": 100 * len(c) / max(len(B), 1)})
    return pd.DataFrame(ra)


def tap_trong_bo(tep):
    p = [x.lower() for x in tep.split("/")[:-1]]
    return "train" if any(x in ("train", "training") for x in p) else "test" if "test" in p else ""


def ro_ri_trong_bo(bam):
    """Trong chinh bo cong khai: bao nhieu anh test co ban trung hoac ban cung anh goc nam o train."""
    ra = []
    for bo, g in bam.assign(tap=bam.tep.map(tap_trong_bo), khoa=bam.tep.map(khoa_ten), lop=[t.split("/")[-2].lower() if "/" in t else "" for t in bam.tep]).groupby("bo"):
        tr, te = g[g.tap == "train"], g[g.tap == "test"].drop_duplicates("sha256")
        if not len(tr) or not len(te):
            continue
        S = set(tr.sha256)
        K = {(l, k) for l, k in zip(tr.lop, tr.khoa) if k}
        a = te.sha256.isin(S)
        b = pd.Series([(l, k) in K for l, k in zip(te.lop, te.khoa)], index=te.index)
        ra.append({"bo": bo, "noi_dung_test": len(te), "trung_byte_voi_train": int(a.sum()), "cung_anh_goc_voi_train": int((b & ~a).sum()),
                   "phan_tram_ro_ri": 100 * float((a | b).mean())})
    return pd.DataFrame(ra)


def ghi(df, p):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding="utf-8", quoting=csv.QUOTE_MINIMAL)


def ma_du_lieu(bang, chung):
    h = hashlib.sha256()
    for t in (bang, chung):
        h.update(t.to_csv(index=False, lineterminator="\n").encode())
    return h.hexdigest()[:16]
