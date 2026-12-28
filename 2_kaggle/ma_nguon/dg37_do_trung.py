# DG37, goi E - do lai anh trung: DINOv2 tim ung vien; voi moi cap, thu moi goc xoay, lat guong, ti le va do dich de can chinh, roi so chi tiet anh. Khong huan luyen gi.
# Khong dung SIFT/ORB: thu tren anh qua be mat min thi qua it diem chi tiet.
# Notebook dg37-6-do-anh-trung goi tep nay theo tung buoc: anh -> dino -> tim -> cap. Moi buoc la mot tien trinh rieng.
# Moi nguong duoc tinh TU DONG theo quy tac da khoa trong 1_du_lieu/KE_HOACH_GOI_E.md (ham "nguong"), khong chon bang mat.
import argparse, hashlib, io, json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HAT = 20261226
TO, NHO, KHUNG = 160, 64, 96             # canh dai cua anh chi tiet: ban so cuoi, ban tim tho; khung vuong khi tim tho
GOC, TILE = [i * 7.5 for i in range(48)], [round(.68 * 1.137 ** i, 4) for i in range(7)]     # tim tho: 48 goc x 7 ti le (0,68 den 1,47) x co/khong lat guong
K_CHUNG, K_TRAIN = 10, 3                 # so nhom ten gan nhat: trong ca kho anh; trong tung tap train cua tung lan chia
SO_TU_TAO = int(os.environ.get("DG37_SO_TU_TAO", 3000)); SO_AM = int(os.environ.get("DG37_SO_AM", 10000))
DINO_REF = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
LUONG = int(os.environ.get("DG37_LUONG", os.cpu_count() or 2))


# ============================ doc anh ============================
def chi_tiet(rgb, canh, s1, s2):
    """Anh chi tiet: anh xam tru nen mo, chia cho do tuong phan tai cho (de vien qua khong lan at vet dom). Vung den hoac trang het (nen, goc trong do xoay) bi loai.
    Tra ve int8, 0 = khong dung. Loc trung vi truoc de bo cham nhieu."""
    import cv2
    g = cv2.medianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 3); h, w = g.shape; t = canh / max(h, w); g = cv2.resize(g, (max(8, round(w * t)), max(8, round(h * t))), interpolation=cv2.INTER_AREA if t < 1 else cv2.INTER_CUBIC)
    m = cv2.erode(((g > 6) & (g < 250)).astype(np.uint8), np.ones((3, 3), np.uint8), borderValue=1).astype(np.float32); g = g.astype(np.float32); mo = lambda z, s: cv2.GaussianBlur(z * m, (0, 0), s) / np.maximum(cv2.GaussianBlur(m, (0, 0), s), 1e-3)
    d = mo(g, s1) - mo(g, s2); d = d / (np.sqrt(np.maximum(mo(d * d, s2), 0)) + 4); q = np.clip(np.rint(d * 40), -127, 127); q[(q == 0)] = 1; q[m == 0] = 0; ra = np.zeros((canh, canh), np.int8); a, b = (canh - q.shape[0]) // 2, (canh - q.shape[1]) // 2; ra[a:a + q.shape[0], b:b + q.shape[1]] = q; return ra


def bien_dang(rgb, r):
    """Tao mot ban bien dang ngau nhien cua anh, giong cac kieu hay gap: xoay goc bat ky, lat, dich, cat bot, doi co, doi sang, nen JPEG."""
    import cv2
    from PIL import Image
    h, w = rgb.shape[:2]; kieu = {"goc": float(r.uniform(-180, 180)) if r.random() < .8 else 0.0, "lat": bool(r.random() < .5), "dich": float(r.uniform(0, .15)), "cat": float(r.uniform(.7, 1)), "co": float(r.uniform(.6, 1.5)), "sang": float(r.uniform(-30, 30)), "tuong_phan": float(r.uniform(.8, 1.2)), "jpeg": int(r.integers(50, 95))}
    x = rgb[:, ::-1] if kieu["lat"] else rgb; huong = r.uniform(0, 2 * math.pi); M = cv2.getRotationMatrix2D((w / 2, h / 2), kieu["goc"], 1.0); M[:, 2] += (kieu["dich"] * w * math.cos(huong), kieu["dich"] * h * math.sin(huong))
    nen = (0, 0, 0) if r.random() < .5 else (255, 255, 255); x = cv2.warpAffine(np.ascontiguousarray(x), M, (w, h), flags=cv2.INTER_LINEAR, borderValue=nen)
    ch, cw = max(16, int(h * kieu["cat"])), max(16, int(w * kieu["cat"])); a, b = int(r.integers(0, h - ch + 1)), int(r.integers(0, w - cw + 1)); x = x[a:a + ch, b:b + cw]
    x = cv2.resize(x, (max(24, int(cw * kieu["co"])), max(24, int(ch * kieu["co"]))), interpolation=cv2.INTER_AREA if kieu["co"] < 1 else cv2.INTER_LINEAR); x = np.clip((x.astype(np.float32) - 128) * kieu["tuong_phan"] + 128 + kieu["sang"], 0, 255).astype(np.uint8)
    o = io.BytesIO(); Image.fromarray(x).save(o, "JPEG", quality=kieu["jpeg"]); return np.asarray(Image.open(o).convert("RGB")), kieu


def _doc(viec):
    """Moi tien trinh lam mot khoi anh, ghi thang vao tep dung chung."""
    import cv2
    from PIL import Image
    cv2.setNumThreads(1); tam, khoi = viec; mo = lambda t: np.lib.format.open_memmap(f"{tam}/{t}.npy", mode="r+"); X, G, C, V = mo("rgb224"), mo("ct_to"), mo("ct_nho"), mo("ct_min"); kieu = {}
    for i, p, sha, tao in khoi:
        b = Path(p).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError(f"Ảnh trên đĩa khác mã băm đã ghi: {p}")
        with Image.open(io.BytesIO(b)) as im:
            rgb = np.asarray(im.convert("RGB"))
        if tao:
            rgb, kieu[i] = bien_dang(rgb, np.random.default_rng([HAT, 7, i]))
        im = Image.fromarray(rgb); w, h = im.size; t = 256 / min(w, h); im = im.resize((max(256, round(w * t)), max(256, round(h * t))), Image.BICUBIC); a, c = (im.size[0] - 224) // 2, (im.size[1] - 224) // 2
        X[i] = np.asarray(im.crop((a, c, a + 224, c + 224))); G[i] = chi_tiet(rgb, TO, 1.0, 6.0); C[i] = chi_tiet(rgb, NHO, .8, 4.0); V[i] = chi_tiet(rgb, TO, .8, 3.0)
    return kieu


def buoc_anh(c):
    nd = pd.read_csv(c["DL"] / "anh.csv", dtype=str); n = len(nd); r = np.random.default_rng([HAT, 1]); bo = np.where(nd.cac_bo.str.contains("sriramr"), "A", np.where(nd.cac_bo.str.contains("swoyam"), "B", "C"))
    m = min(SO_TU_TAO // 2, (bo == "B").sum(), (bo == "C").sum()); goc = np.sort(np.concatenate([r.choice(np.flatnonzero(bo == b), m, replace=False) for b in "BC"])); N = n + len(goc); t = c["TAM"]
    print(f"{n:,} ảnh thật và {len(goc):,} ảnh tự biến dạng để đo tỉ lệ bắt được", flush=True)
    for ten, kt, co in (("rgb224", np.uint8, (N, 224, 224, 3)), ("ct_to", np.int8, (N, TO, TO)), ("ct_nho", np.int8, (N, NHO, NHO)), ("ct_min", np.int8, (N, TO, TO))):
        np.lib.format.open_memmap(t / f"{ten}.npy", mode="w+", dtype=kt, shape=co).flush()
    P = [str(Path(c["goc_bo"][b]) / x) for b, x in zip(nd.bo, nd.tep)]; viec = [(i, P[i], nd.sha256[i], False) for i in range(n)] + [(n + j, P[g], nd.sha256[g], True) for j, g in enumerate(goc)]
    khoi = [(str(t), viec[a:a + 200]) for a in range(0, N, 200)]; t0, kieu = time.time(), {}
    with ProcessPoolExecutor(LUONG) as ex:
        for j, k in enumerate(ex.map(_doc, khoi), 1):
            kieu.update(k)
            if j % 25 == 0 or j == len(khoi):
                print(f"  {min(j * 200, N):,}/{N:,} ảnh, {min(j * 200, N) / (time.time() - t0):.0f} ảnh/giây", flush=True)
    pd.DataFrame([{"vt": n + j, "goc_vt": int(g), "bo": bo[g], **kieu[n + j]} for j, g in enumerate(goc)]).to_csv(c["RA"] / "anh_tu_tao.csv", index=False)


# ============================ DINOv2 va danh sach cap ============================
def dac_trung(c):
    import torch
    tb = torch.device("cuda" if torch.cuda.is_available() else "cpu"); X = np.load(c["TAM"] / "rgb224.npy", mmap_mode="r")
    if os.environ.get("DG37_DINO_GIA"):                                   # chi de thu tren may khong co mang: anh thu nho lam dac trung
        F = np.asarray(X[:, ::14, ::14].reshape(len(X), -1), np.float32); F -= F.mean(1, keepdims=True)
    else:
        m = torch.hub.load(f"facebookresearch/dinov2:{DINO_REF}", "dinov2_vits14", pretrained=True, trust_repo=True, skip_validation=True).eval().to(tb); F = []; tbinh, dlech = (torch.tensor(v, device=tb).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        with torch.inference_mode():
            for a in range(0, len(X), 256):
                F.append(m((torch.from_numpy(np.array(X[a:a + 256])).to(tb).permute(0, 3, 1, 2).float().div(255) - tbinh) / dlech).float().cpu().numpy())
        F = np.concatenate(F)
    F /= np.linalg.norm(F, axis=1, keepdims=True); assert np.isfinite(F).all(); np.save(c["TAM"] / "dino.npy", F); return F, tb


def gan_nhat_theo_nhom(F, hoi, kho, nhom, k, tb, bo_minh=True, lay=400):
    """Voi moi anh trong `hoi`: k nhom ten khac nhau gan nhat trong `kho`, moi nhom lay anh giong nhat. Tra ve (dong, vi tri anh, cos)."""
    import torch
    K = torch.from_numpy(F[kho]).to(tb); nk = nhom[kho]; ra = [[], [], []]; lay = min(lay, len(kho))
    for a in range(0, len(hoi), 1024):
        s, j = (torch.from_numpy(F[hoi[a:a + 1024]]).to(tb) @ K.T).topk(lay, 1); s, j = s.cpu().numpy(), j.cpu().numpy(); g = nk[j]
        for d in range(len(s)):
            _, dau = np.unique(g[d], return_index=True); dau.sort(); dau = dau[g[d][dau] != nhom[hoi[a + d]]] if bo_minh else dau; dau = dau[:k]
            ra[0].append(np.full(len(dau), hoi[a + d])); ra[1].append(kho[j[d][dau]]); ra[2].append(s[d][dau])
    return tuple(np.concatenate(v) for v in ra)


def anh_guong(nd, Z, k):
    """Anh cham cho phep do nguoc: cum ghep cap (chi co trong train sach) ma co anh trong phan test; moi cum mot anh, chon theo ma bam. Giong kiem_gop_y_v4.py."""
    cum = nd.cum.values; te = Z[f"test__{k:02d}"].astype(int); ro, sa = set(cum[Z[f"abc__{k:02d}__ro"]]), set(cum[Z[f"abc__{k:02d}__sach"]]); v = te[[x in sa and x not in ro for x in cum[te]]]
    return pd.DataFrame({"vt": v, "c": cum[v], "s": nd.sha256.values[v]}).sort_values("s").drop_duplicates("c").vt.values.astype(int)


def buoc_dino(c):
    """Lap danh sach cap can so. Moi cap mot dong (a < b), kem cac co cho biet cap den tu dau."""
    nd = pd.read_csv(c["DL"] / "anh.csv", dtype=str); n = len(nd); F, tb = dac_trung(c); print("Xong đặc trưng DINOv2 trên", tb, flush=True); _, nhom = np.unique(nd.cum_ten.values, return_inverse=True); loai = nd.loai.values
    tat = np.arange(n); tt = pd.read_csv(c["RA"] / "anh_tu_tao.csv"); nhom_ = np.r_[nhom, np.arange(nhom.max() + 1, nhom.max() + 1 + len(tt))]; P = []
    them = lambda a, b, co: P.append(pd.DataFrame({"a": np.minimum(a, b), "b": np.maximum(a, b), "co": co}))
    a, b, _ = gan_nhat_theo_nhom(F, tat, tat, nhom, K_CHUNG, tb); them(a, b, 1); print(f"  ứng viên chung: {len(a):,}", flush=True)
    Z = np.load(c["DL"] / "chia.npz"); cham = pd.read_csv(c["DL"] / "cham.csv", keep_default_na=False); cham = cham[cham.nhom == "abc"]
    for k in sorted(set(cham.cap)):
        for ben in ("ro", "sach"):
            a, b, _ = gan_nhat_theo_nhom(F, np.r_[cham.vt.values[cham.cap.values == k].astype(int), anh_guong(nd, Z, k)], Z[f"abc__{k:02d}__{ben}"].astype(int), nhom, K_TRAIN, tb); them(a, b, 2)
    print("  xong ứng viên trong từng tập train", flush=True)
    g = pd.read_csv(c["DL"] / "cap_gan_giong.csv", dtype=str); vt = pd.Series(tat, index=nd.sha256); g = g[g.sha_a.isin(vt.index) & g.sha_b.isin(vt.index)]; a, b = vt[g.sha_a].values, vt[g.sha_b].values; m = nhom[a] != nhom[b]; them(a[m], b[m], 4)
    r = np.random.default_rng([HAT, 2]); A = nd[nd.cac_bo.str.contains("sriramr")]; goc_ = {x: i for i, x in zip(A.index, A.cum_ten) if nd.tep[i].split("/")[-1].startswith("Screen Shot")}
    v = np.array([(goc_[x], i) for i, x in zip(A.index, A.cum_ten) if x in goc_ and goc_[x] != i]).reshape(-1, 2); them(v[:, 0], v[:, 1], 8)          # ban goc va tung ban bien dang cua bo A: chac chan cung anh
    h = np.sort(r.choice(n, min(SO_AM, n), replace=False)); am = []
    for l in sorted(set(loai)):                                                                                                                    # anh giong nhat nhung KHAC LOAI QUA: chac chan khac anh
        i = h[loai[h] == l]; k_ = tat[loai != l]
        if len(i) and len(k_):
            x, y, _ = gan_nhat_theo_nhom(F, i, k_, nhom, 1, tb); am.append((x, y))
    them(np.concatenate([x for x, _ in am]), np.concatenate([y for _, y in am]), 16)
    if (c["DL"] / "soat_cap_danh_sach.csv").is_file() or Path("soat_cap_danh_sach.csv").is_file():
        s = pd.read_csv(next(p for p in (Path("soat_cap_danh_sach.csv"), c["DL"] / "soat_cap_danh_sach.csv") if p.is_file()), dtype=str); s = s[s.sha256_a.isin(vt.index) & s.sha256_b.isin(vt.index)]; them(vt[s.sha256_a].values, vt[s.sha256_b].values, 32)
    them(tt.goc_vt.values, tt.vt.values, 64); x = pd.concat(P, ignore_index=True); x = x[x.a != x.b]; x = x.groupby(["a", "b"]).co.agg(lambda v: int(np.bitwise_or.reduce(v.values))).reset_index() if len(x) < 5000 else gop_co(x)
    if os.environ.get("DG37_THU_CAP"):                                    # chi khi thu tren may khong co GPU: lay bot cap cua tung nguon
        x = pd.concat([x[(x.co & k) > 0].sample(frac=1, random_state=1).head(int(os.environ["DG37_THU_CAP"])) for k in CO.values()]).drop_duplicates(["a", "b"]).sort_values(["a", "b"]).reset_index(drop=True)
    x["cos"] = np.concatenate([(F[x.a.values[i:i + 100000]] * F[x.b.values[i:i + 100000]]).sum(1) for i in range(0, len(x), 100000)]).round(5)
    x["uu_tien"] = np.where((x.co & (8 | 16 | 32 | 64)) > 0, 0, np.where((x.co & 2) > 0, 1, np.where((x.co & 4) > 0, 2, 3))); x = x.sort_values(["uu_tien", "a", "b"]).reset_index(drop=True); x.to_csv(c["TAM"] / "cap.csv", index=False)      # neu thieu gio thi bo tu cuoi
    # anh tu tao: anh goc co nam trong K_CHUNG nhom gan nhat khong
    a, b, _ = gan_nhat_theo_nhom(F, tt.vt.values, tat, nhom_, K_CHUNG, tb); dung = dict(zip(tt.vt, nhom[tt.goc_vt.values])); trung = {v for v, y in zip(a, b) if nhom[y] == dung[v]}; tt["ung_vien_co_goc"] = [int(v in trung) for v in tt.vt]
    # bo A: gia nhu khong biet ten, moi ban co tim ra ban khac cua chinh no trong K_CHUNG anh gan nhat (moi anh khac nhau mot nhom) khong
    ia = A.index.values; ia = ia[r.permutation(len(ia))[:3000]]; a, b, _ = gan_nhat_theo_nhom(F, ia, tat, np.arange(n), K_CHUNG, tb); co = {v for v, y in zip(a, b) if nhom[y] == nhom[v]}
    tt.to_csv(c["RA"] / "anh_tu_tao.csv", index=False); (c["RA"] / "ung_vien.json").write_text(json.dumps({"bo_A_tim_ra_ban_khac_phan_tram": round(100 * len(co) / len(ia), 2), "tu_tao_tim_ra_goc_phan_tram": round(100 * float(tt.ung_vien_co_goc.mean()), 2)}), encoding="utf-8")
    print(f"{len(x):,} cặp khác nhau cần so. Theo nguồn:", {t: int(((x.co & k) > 0).sum()) for t, k in CO.items()}, flush=True)


CO = {"ung_vien_chung": 1, "ung_vien_trong_train": 2, "chi_noi_bang_ma_bam": 4, "bo_A_cung_anh": 8, "khac_loai_qua": 16, "da_soat_mat": 32, "tu_tao": 64}


def gop_co(x):
    """Gop cac dong trung cap, cong don co. Nhanh hon groupby.agg khi co vai tram nghin dong."""
    x = x.sort_values(["a", "b"], kind="stable").reset_index(drop=True); dau = np.flatnonzero(np.r_[True, (x.a.values[1:] != x.a.values[:-1]) | (x.b.values[1:] != x.b.values[:-1])])
    return pd.DataFrame({"a": x.a.values[dau], "b": x.b.values[dau], "co": np.bitwise_or.reduceat(x.co.values, dau)})


# ============================ tim cach can chinh (GPU) ============================
class TimTho:
    """Bien doi p_b = s R(goc) L p_a + t, p tinh tu tam anh, don vi la canh dai cua anh. Do dich t duoc tim het bang FFT."""

    def __init__(s, D, tb):
        import torch
        s.t, s.tb = torch, tb; X = torch.zeros(len(D), 1, KHUNG, KHUNG, dtype=torch.int8); o = (KHUNG - NHO) // 2; X[:, 0, o:o + NHO, o:o + NHO] = torch.from_numpy(np.array(D)); s.X = X.to(tb)
        s.luoi = torch.tensor([(l, g, k) for l in (0, 1) for g in GOC for k in TILE], dtype=torch.float32, device=tb)

    def bien(s, x, th):
        """x (m, 1, K, K), th (m, v, 3) = (lat, goc, ti le) -> bien doi Fourier (m, v, K, K/2 + 1) da chuan hoa."""
        t = s.t; m, v = th.shape[:2]; g = th[..., 1] * math.pi / 180; c, n = t.cos(g) / th[..., 2], t.sin(g) / th[..., 2]; l = 1 - 2 * th[..., 0]       # nghich dao: L^-1 R^-1 / s
        A = t.zeros(m, v, 2, 3, device=s.tb); A[..., 0, 0], A[..., 0, 1], A[..., 1, 0], A[..., 1, 1] = c * l, n * l, -n, c
        y = t.nn.functional.grid_sample(x.float().repeat_interleave(v, 0), t.nn.functional.affine_grid(A.view(-1, 2, 3), (m * v, 1, KHUNG, KHUNG), align_corners=False), align_corners=False)[:, 0]
        return t.fft.rfft2(y / y.flatten(1).norm(dim=1).clamp_min(1e-3)[:, None, None]).view(m, v, KHUNG, -1)

    def dinh(s, FA, b, giu):
        """FA (m, v, ...), b (m,) -> diem va do dich cua `giu` bien the tot nhat."""
        t = s.t; y = s.X[b, 0].float(); FB = t.fft.rfft2(y / y.flatten(1).norm(dim=1).clamp_min(1e-3)[:, None, None]); c = t.fft.irfft2(FA.conj() * FB[:, None], s=(KHUNG, KHUNG)).flatten(2); d, i = c.max(2); d, v = d.topk(giu, 1); i = i.gather(1, v)
        dy, dx = i // KHUNG, i % KHUNG; f = lambda z: t.where(z >= KHUNG // 2, z - KHUNG, z).float() / NHO; return d, v, f(dx), f(dy)

    def __call__(s, a, b, lo=48):
        """Tra ve (n, 6): diem, lat, goc, ti le, dx, dy."""
        t = s.t; ra = np.zeros((len(a), 6), np.float32); lech = t.tensor([(0, g, k) for g in (-3, -1.5, 0, 1.5, 3) for k in (.95, 1, 1.05)], device=s.tb); V = len(s.luoi)
        with t.inference_mode():
            for i in range(0, len(a), lo):
                u, z = np.unique(a[i:i + lo], return_inverse=True); bt = t.from_numpy(np.asarray(b[i:i + lo])).to(s.tb); z = t.from_numpy(z).to(s.tb); ut = t.from_numpy(u).to(s.tb); m = len(bt)
                FA = s.bien(s.X[ut], s.luoi[None].expand(len(u), V, 3)); d, v, _, _ = s.dinh(FA[z], bt, 3); th = s.luoi[v]                                    # 3 cach tot nhat
                th = (th[:, :, None] * t.tensor([1., 1., 0.], device=s.tb) + t.stack([t.zeros(m, 3, 15, device=s.tb), lech[:, 1].expand(m, 3, 15), th[:, :, None, 2] * lech[:, 2]], 3)).view(m, 45, 3)
                d, v, dx, dy = s.dinh(s.bien(s.X[ut[z]], th), bt, 1); k = th[t.arange(m, device=s.tb), v[:, 0]]; ra[i:i + lo] = t.cat([d, k, dx, dy], 1).cpu().numpy()
        return ra


def buoc_tim(c, gpu, so_gpu):
    import torch
    tb = torch.device("cuda" if torch.cuda.is_available() else "cpu"); x = pd.read_csv(c["TAM"] / "cap.csv"); a, b = x.a.values, x.b.values; khoi = np.arange(len(x)) // 960; phan = np.flatnonzero(khoi % so_gpu == gpu); han = time.time() + float(os.environ.get("DG37_GIO_TIM", 6)) * 3600; m = TimTho(np.load(c["TAM"] / "ct_nho.npy"), tb); t0, ra, K = time.time(), [], 9600 if tb.type == "cuda" else 480
    for i in range(0, len(phan), K):
        if time.time() > han:
            print(f"  Hết giờ dành cho bước này: bỏ {len(phan) - i:,} cặp ít quan trọng nhất ở cuối danh sách.", flush=True); break
        j = phan[i:i + K]; ra.append(m(a[j], b[j], 48 if tb.type == "cuda" else 8)); n = min(i + K, len(phan)); g = time.time() - t0
        if (i // K) % 3 == 0 or n == len(phan):
            print(f"  {n:,}/{len(phan):,} cặp, {n / g:.0f} cặp/giây, còn khoảng {(len(phan) - n) / (n / g) / 60:.0f} phút", flush=True)
    ra = np.concatenate(ra); np.savez(c["TAM"] / f"tim_{gpu}.npz", vt=phan[: len(ra)], ra=ra)


# ============================ chinh ki va cham tung cap (CPU) ============================
LECH = 1.08                              # hai chieu duoc co gian lech nhau toi da 8%


def ma_tran(k, canh):
    """(lat, goc, ti le, dx, dy) -> ma tran 2x3 dua diem anh cua a sang b, tren khung vuong canh x canh."""
    l, g, s, dx, dy = k; g = math.radians(g); c, n = s * math.cos(g), s * math.sin(g); u = -1 if l > .5 else 1; o = (canh - 1) / 2; A = np.array([[c * u, -n], [n * u, c]]); return np.c_[A, np.array([o + dx * canh, o + dy * canh]) - A @ np.array([o, o])]


def cham(a, b, H):
    """He so tuong quan cua hai anh chi tiet tren phan chung con dung duoc, va phan chung chiem bao nhieu phan dung duoc nho hon."""
    import cv2
    mb = b != 0; kt = b.shape[::-1]; x = cv2.warpAffine(a, H.astype(np.float32), kt, flags=cv2.INTER_LINEAR); ma = cv2.warpAffine((a != 0).astype(np.float32), H.astype(np.float32), kt, flags=cv2.INTER_LINEAR) > .99; m = ma & mb; n = int(m.sum()); it = min(int(mb.sum()), int(ma.sum()) if ma.any() else 0, )
    if n < 500:
        return 0.0, 0.0
    u, v = x[m], b[m]; u, v = u - u.mean(), v - v.mean(); return float((u * v).sum() / max(math.sqrt(float((u * u).sum() * (v * v).sum())), 1e-6)), n / max(it, 1)


def can_chinh(a, b, k):
    """Chinh ki cach can chinh tim duoc bang ECC (mo truoc, ro sau), giu ban khop nhat. Tra ve ma tran, tuong quan ca anh, phan chung."""
    import cv2
    a, b = a.astype(np.float32), b.astype(np.float32); H = ma_tran(k, TO); tot = cham(a, b, H); mb = (b != 0).astype(np.uint8)
    for kieu, lam_mo, vong in ((cv2.MOTION_AFFINE, 9, 25), (cv2.MOTION_AFFINE, 3, 25)):
        try:
            K = cv2.invertAffineTransform(H).astype(np.float32); _, K = cv2.findTransformECC(b, a, K, kieu, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, vong, 1e-4), mb, lam_mo); H2 = cv2.invertAffineTransform(K); sv = np.linalg.svd(H2[:, :2], compute_uv=False); m = cham(a, b, H2)
        except cv2.error:
            break
        if .5 < sv[1] and sv[0] < 2 and sv[0] < LECH * sv[1] and m[0] > tot[0]:                    # khong cho bop meo qua nay thanh qua kia
            tot, H = m, H2
    return H, tot


O, CO_CT = 13, 10.0                      # canh o vuong (diem anh, tren anh canh dai 160) va muc chi tiet toi thieu de mot o duoc tinh


def giong_theo_o(a, b, H):
    """Diem chinh: trung binh he so tuong quan trong tung o 13 x 13, chi lay o co chi tiet o IT NHAT mot anh. Vet dom co o anh nay ma thieu o anh kia thi keo diem xuong."""
    import cv2
    a, b = a.astype(np.float32), b.astype(np.float32); kt = b.shape[::-1]; H = H.astype(np.float32); x = cv2.warpAffine(a, H, kt, flags=cv2.INTER_LINEAR); m = ((cv2.warpAffine((a != 0).astype(np.float32), H, kt, flags=cv2.INTER_LINEAR) > .99) & (b != 0)).astype(np.float32)
    bx = lambda z: cv2.blur(z, (O, O), borderType=cv2.BORDER_CONSTANT); f = np.maximum(bx(m), 1e-6); u, v = x * m, b * m; mu, mv = bx(u) / f, bx(v) / f; su, sv = np.sqrt(np.maximum(bx(u * u) / f - mu * mu, 0)), np.sqrt(np.maximum(bx(v * v) / f - mv * mv, 0))
    ok = (f >= .6) & (m > 0) & (np.maximum(su, sv) >= CO_CT); return (float(((bx(u * v) / f - mu * mv) / (su * sv + 16))[ok].mean()), int(ok.sum())) if ok.sum() >= 200 else (0.0, int(ok.sum()))


def so_cap(a, b, va, vb, k):
    """Tra ve (diem theo o, phan chung, tuong quan ca anh, so diem anh duoc tinh)."""
    H, (tq, phu) = can_chinh(a, b, k); d, n = giong_theo_o(va, vb, H); return d, phu, tq, n


def _so_khoi(viec):
    import cv2
    cv2.setNumThreads(1); tam, a, b, k = viec; D, V = (np.load(f"{tam}/{t}.npy", mmap_mode="r") for t in ("ct_to", "ct_min")); return [so_cap(D[x], D[y], V[x], V[y], z) for x, y, z in zip(a, b, k)]


def buoc_cap(c):
    x = pd.read_csv(c["TAM"] / "cap.csv"); Z = [np.load(p) for p in sorted(c["TAM"].glob("tim_*.npz"))]; vt = np.concatenate([z["vt"] for z in Z]); T = np.concatenate([z["ra"] for z in Z]); o = np.argsort(vt); vt, T = vt[o], T[o]; assert len(set(vt)) == len(vt); bo = len(x) - len(vt); x = x.iloc[vt].reset_index(drop=True); T[:, 1] = np.round(T[:, 1])
    print(f"{len(x):,} cặp đã tìm cách khớp, bỏ {bo:,} cặp vì hết giờ", flush=True)
    th = np.random.default_rng([HAT, 3]).permutation(len(x)); K = 250; v = [(str(c["TAM"]), x.a.values[th[i:i + K]], x.b.values[th[i:i + K]], T[th[i:i + K], 1:]) for i in range(0, len(x), K)]; ra = np.zeros((len(x), 4)); t0 = time.time()
    with ProcessPoolExecutor(LUONG) as ex:
        for j, k in enumerate(ex.map(_so_khoi, v)):
            ra[th[j * K:j * K + K]] = k; m = min((j + 1) * K, len(x)); g = time.time() - t0
            if (j + 1) % 40 == 0 or j + 1 == len(v):
                print(f"  {m:,}/{len(x):,} cặp, {m / g:.0f} cặp/giây, còn khoảng {(len(x) - m) / (m / g) / 60:.0f} phút", flush=True)
    x["diem"], x["phan_chung"], x["tq_ca_anh"], x["so_diem_anh"], x["tim_tho"] = ra[:, 0].round(4), ra[:, 1].round(3), ra[:, 2].round(4), ra[:, 3].astype(int), T[:, 0].round(4); x["lat"], x["goc"], x["ti_le"] = T[:, 1].astype(int), T[:, 2].round(1), T[:, 3].round(3); assert np.isfinite(x.diem).all(); (c["RA"] / "bo_vi_het_gio.txt").write_text(str(bo)); x.drop(columns="uu_tien").to_csv(c["RA"] / "cap_da_so.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


# ============================ nguong tu dong va ket luan tung cap ============================
def nua(ten):
    """Chia doi theo nhom ten: 0 de dat nguong, 1 de cham may do."""
    return np.array([int(hashlib.sha256(f"{HAT}|nua|{t}".encode()).hexdigest(), 16) & 1 for t in ten])


PHU, GIO_XA = .35, 600                   # phan chung it nhat 35% phan dung duoc cua anh nho hon; hai anh bo A cach nhau tren 600 giay coi nhu khac anh


def gio_chup(nd):
    """Gio chup (giay) cua anh bo A, doc tu ten tep; anh khac la nan."""
    g = nd.tep.str.extract(r"(\d{4}-\d\d-\d\d) at (\d+\.\d\d\.\d\d) ?([AP]M)"); t = (pd.to_datetime(g[0] + " " + g[1] + g[2], format="%Y-%m-%d %I.%M.%S%p", errors="coerce") - pd.Timestamp("1970-01-01")).dt.total_seconds(); return t.where(nd.cac_bo.str.contains("sriramr")).values


def loai_cap(x, nd):
    """Cac nhom cap biet truoc dap an. khac_loai: khac loai qua. xa_gio: ung vien DINOv2 cung bo A, cung loai va nhan, chup cach tren 10 phut."""
    n = len(nd); b = np.minimum(x.b.values, n - 1); a = x.a.values; that = x.b.values < n; t = gio_chup(nd); nh = (nd.loai + "/" + nd.nhan).values; d = np.abs(t[a] - t[b])
    return {"khac_loai": ((x.co.values & 16) > 0) & that, "xa_gio": that & ((x.co.values & 3) > 0) & (nh[a] == nh[b]) & (d > GIO_XA), "gan_gio": that & (nh[a] == nh[b]) & (d > 0) & (d <= 60), "bo_A_cung_anh": (x.co.values & 8) > 0, "tu_tao": (x.co.values & 64) > 0}


def nguong(x, nd):
    """Quy tac da khoa, chi dung NUA 0: diem thap nhat thoa ca hai dieu: toi da 0,1% cap khac loai qua lot qua, va toi da 1% cap xa gio lot qua. Khong thap hon 0,5.
    Ban chat: toi da 0,05% cap khac loai va 0,5% cap xa gio."""
    h = nua(nd.cum_ten.values)[x.a.values] == 0; L = loai_cap(x, nd); d = np.where(x.phan_chung >= PHU, x.diem, 0); u, v = np.sort(d[L["khac_loai"] & h])[::-1], np.sort(d[L["xa_gio"] & h])[::-1]; muc = lambda z, t: float(z[int(math.floor(t * len(z)))]) + 1e-4 if len(z) else 0.0
    return {"diem": round(max(.5, muc(u, .001), muc(v, .01)), 4), "diem_chat": round(max(.5, muc(u, .0005), muc(v, .005)), 4), "so_cap_dat_nguong": {"khac_loai": len(u), "xa_gio": len(v)}}


def la_cung_anh(x, t):
    return ((x.diem >= t) & (x.phan_chung >= PHU)).values


def ma_tep(p):
    """Ma cua mot tep ma nguon, khong phu thuoc dau xuong dong o cuoi."""
    return hashlib.sha256(Path(p).read_text(encoding="utf-8").rstrip().encode()).hexdigest()[:16]


def doc_cau_hinh(p):
    c = json.loads(Path(p).read_text(encoding="utf-8")); c["DL"], c["TAM"], c["RA"] = Path(c["du_lieu"]), Path(c["tam"]), Path(c["ra"]); c["TAM"].mkdir(parents=True, exist_ok=True); c["RA"].mkdir(parents=True, exist_ok=True); return c


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(); p.add_argument("buoc", choices=["anh", "dino", "tim", "cap"]); p.add_argument("--cau_hinh", required=True); p.add_argument("--gpu", type=int, default=0); p.add_argument("--so_gpu", type=int, default=1); p = p.parse_args(); c = doc_cau_hinh(p.cau_hinh); t0 = time.time()
    {"anh": buoc_anh, "dino": buoc_dino, "tim": lambda c: buoc_tim(c, p.gpu, p.so_gpu), "cap": buoc_cap}[p.buoc](c); print(f"— xong bước {p.buoc}, {(time.time() - t0) / 60:.1f} phút", flush=True)
