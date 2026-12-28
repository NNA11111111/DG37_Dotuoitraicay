# DG37 - huan luyen DINOv2 ViT-S/14 va ResNet18 (dong bang, tinh chinh) tren hai cach chia, 3 hat giong: 24 luot.
# Notebook dg37-2-huan-luyen goi tep nay theo tung buoc: anh -> mang -> chay -> tonghop.
#
# Giu nguyen sieu tham so cua nhom: 15 epoch, batch 32, AdamW, lr dau 1e-3, lr khoi cuoi 1e-4, weight decay 1e-4,
# CrossEntropy co trong so lop, chon epoch theo Macro-F1 cua val, mang o che do eval, khong tang cuong anh.
# Vi phan than mang khong doi va anh dau vao co dinh, dau vao cua khoi duoc tinh chinh cung co dinh: tinh mot lan
# roi luu (z), sau do chi chay khoi cuoi. Ket qua nhu chay ca mang, chi khac sai so lam tron float16.
import argparse, copy, csv, hashlib, io, json, math, os, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

DINO_REF = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"   # dung ban DINOv2 cua nhom
MANG, KIEU, CACH = ("DINOv2", "ResNet18"), ("frozen", "finetune"), ("goc", "sach")
NHAN = {"Fresh": 0, "Rotten": 1}
MUC_RO = ("trung_byte", "cung_anh_goc", "gan_giong", "khong")


def doc_cau_hinh(p):
    c = json.loads(Path(p).read_text(encoding="utf-8"))
    c["TAM"], c["RA"], c["DL"] = Path(c["tam"]) / c["che_do"], Path(c["ra"]) / c["che_do"], Path(c["du_lieu"])
    c["TAM"].mkdir(parents=True, exist_ok=True); c["RA"].mkdir(parents=True, exist_ok=True)
    return c


def ghi_json(p, v):
    t = Path(str(p) + ".part"); t.write_text(json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8"); t.replace(p)


def ghi_csv(p, df):
    t = Path(str(p) + ".part"); df.to_csv(t, index=False, encoding="utf-8"); t.replace(p)


# ---------- Buoc 1: chon anh, giai ma mot lan ----------
def lap_muc_luc(c):
    """muc_luc.csv: moi anh khac nhau mot dong. tap.csv: tung (cach, tap, anh, so tep)."""
    chia = pd.read_csv(c["DL"] / "chia.csv", dtype=str)
    nd = pd.read_csv(c["DL"] / "noi_dung_va_cum.csv", dtype=str)
    chung = pd.read_csv(c["DL"] / "test_chung.csv", dtype=str)
    tap = chia.groupby(["cach", "tap", "sha256", "nhan", "loai"]).size().rename("so_tep").reset_index()
    f_m = c["DL"] / "mendeley.csv"
    m = pd.read_csv(f_m, dtype=str) if f_m.is_file() and c.get("goc_mendeley") else None
    if m is not None:
        m = m[m.dung_de_thu == "True"]
    if c["che_do"] == "thu":  # chay thu: vai chuc anh moi tap, van giu phan test chung
        r, C = random.Random(42), set(chung.sha256)
        g = []
        for (cach, t, nhan), b in tap.groupby(["cach", "tap", "nhan"]):
            b = b.sample(frac=1, random_state=r.randint(0, 9999))
            if t == "test":
                b = pd.concat([b[b.sha256.isin(C)].sort_values("sha256").head(48), b[~b.sha256.isin(C)].head(24)])
            g.append(b.head({"train": 128, "val": 48}.get(t, 72)))
        tap = pd.concat(g)
        m = None if m is None else m.groupby(["loai", "nhan"]).head(6)
    can = nd[nd.sha256.isin(set(tap.sha256))][["sha256", "bo", "tep", "loai", "nhan"]]
    if m is not None:
        can = pd.concat([can, m[["sha256", "tep", "loai", "nhan"]].assign(bo="mendeley")])
    can = can.drop_duplicates("sha256").sort_values(["bo", "sha256"]).reset_index(drop=True)
    vt = pd.Series(can.index, index=can.sha256)
    tap["vt"] = tap.sha256.map(vt)
    assert tap.vt.notna().all(), "chia.csv có ảnh không nằm trong noi_dung_va_cum.csv"
    return can, tap.sort_values(["cach", "tap", "sha256"]).reset_index(drop=True)


def _bien_doi():
    from torchvision import transforms as T
    return T.Compose([T.Resize(256, interpolation=T.InterpolationMode.BICUBIC), T.CenterCrop(224)])


def _giai_ma(viec):
    from PIL import Image
    p_ra, n, bo_viec = viec
    X, bd = np.lib.format.open_memmap(p_ra, mode="r+"), _bien_doi()
    for i, p, sha in bo_viec:
        b = Path(p).read_bytes()
        if hashlib.sha256(b).hexdigest() != sha:
            raise ValueError(f"Ảnh trên đĩa khác mã băm đã ghi: {p}")
        with Image.open(io.BytesIO(b)) as im:
            X[i] = np.asarray(bd(im.convert("RGB")))
    return len(bo_viec)


def buoc_anh(c):
    can, tap = lap_muc_luc(c)
    ma = hashlib.sha256("".join(can.sha256).encode()).hexdigest()
    xong, p = c["TAM"] / "anh_xong.txt", c["TAM"] / "anh.npy"
    can.to_csv(c["TAM"] / "muc_luc.csv", index=False); tap.to_csv(c["TAM"] / "tap.csv", index=False)
    if xong.is_file() and xong.read_text() == ma and p.is_file():
        print("Ảnh đã giải mã sẵn trong phiên này."); return
    for f in c["TAM"].glob("*_xong.txt"):
        f.unlink()
    n = len(can)
    print(f"Giải mã {n:,} ảnh về 224×224, cần {n*150528/2**30:.1f} GB trên đĩa tạm", flush=True)
    np.lib.format.open_memmap(p, mode="w+", dtype=np.uint8, shape=(n, 224, 224, 3)).flush()
    goc = {**c["goc_bo"], "mendeley": c.get("goc_mendeley")}
    viec = [(i, str(Path(goc[b]) / t), s) for i, (b, t, s) in enumerate(zip(can.bo, can.tep, can.sha256))]
    t0, k = time.time(), 0
    khoi = [(str(p), n, viec[a:a + 200]) for a in range(0, n, 200)]
    with ProcessPoolExecutor(c.get("so_tien_trinh") or os.cpu_count() or 2) as ex:
        for j, m in enumerate(ex.map(_giai_ma, khoi), 1):
            k += m
            if j % 20 == 0 or k == n:
                print(f"  {k:,}/{n:,} ảnh, {k/(time.time()-t0):.0f} ảnh/giây", flush=True)
    xong.write_text(ma)


# ---------- Buoc 2: phan than mang (co dinh) ----------
def tao_mang(ten):
    """Tra ve (mang day du cho ra dac trung, khoi tinh chinh dau tien, phan duoi, so chieu)."""
    import torch
    from torch import nn

    class DuoiDINO(nn.Module):
        def __init__(s, khoi, chuan):
            super().__init__(); s.khoi, s.chuan = khoi, chuan

        def forward(s, z):
            return s.chuan(s.khoi(z))[:, 0]

    class DuoiResNet(nn.Module):
        def __init__(s, l4, gop):
            super().__init__(); s.l4, s.gop = l4, gop

        def forward(s, z):
            return torch.flatten(s.gop(s.l4(z)), 1)

    if ten == "DINOv2":
        if os.environ.get("DG37_DINO_GIA"):  # chi de thu tren may khong mang: cung kien truc, trong so ngau nhien
            import timm
            torch.manual_seed(0)
            m = timm.create_model("vit_small_patch14_dinov2", pretrained=False, num_classes=0, img_size=224)
        else:
            m = torch.hub.load(f"facebookresearch/dinov2:{DINO_REF}", "dinov2_vits14", pretrained=True, trust_repo=True, skip_validation=True)
        m.eval()
        return m, m.blocks[-1], DuoiDINO(m.blocks[-1], m.norm), m.embed_dim
    from torchvision.models import ResNet18_Weights, resnet18
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    d, m.fc = m.fc.in_features, nn.Identity()
    m.eval()
    return m, m.layer4, DuoiResNet(m.layer4, m.avgpool), d


def thiet_bi():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def buoc_mang(c, ten):
    import torch
    can = pd.read_csv(c["TAM"] / "muc_luc.csv", dtype=str)
    ma = hashlib.sha256("".join(can.sha256).encode()).hexdigest()
    xong = c["TAM"] / f"{ten}_xong.txt"
    if xong.is_file() and xong.read_text() == ma:
        print(f"{ten}: đã tính sẵn trong phiên này."); return
    tb = thiet_bi()
    m, khoi, duoi, d = tao_mang(ten)
    m.requires_grad_(False).to(tb)
    giu = {}
    moc = khoi.register_forward_pre_hook(lambda _, a: giu.__setitem__("z", a[0]))
    X = np.load(c["TAM"] / "anh.npy", mmap_mode="r")
    tbinh, dlech = (torch.tensor(v, device=tb).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
    n, lo = len(X), 128 if tb.type == "cuda" else 32
    Z = F = None
    t0 = time.time()
    with torch.no_grad():
        for a in range(0, n, lo):
            x = torch.from_numpy(np.array(X[a:a + lo])).to(tb).permute(0, 3, 1, 2).float().div(255)
            f = m((x - tbinh) / dlech).float()
            z = giu["z"].half()
            if Z is None:
                Z = np.lib.format.open_memmap(c["TAM"] / f"{ten}_z.npy", mode="w+", dtype=np.float16, shape=(n, *z.shape[1:]))
                F = np.lib.format.open_memmap(c["TAM"] / f"{ten}_f.npy", mode="w+", dtype=np.float32, shape=(n, d))
                g = duoi(z.float())  # tu kiem: khoi cuoi chay tu z phai cho dung dac trung cua ca mang
                cos = torch.nn.functional.cosine_similarity(g, f).min().item()
                lech = ((g - f).abs().max() / f.std()).item()
                print(f"{ten}: tự kiểm phần lưu sẵn, cos nhỏ nhất {cos:.6f}, lệch lớn nhất {lech:.4f} độ lệch chuẩn", flush=True)
                if not (cos > 0.999 and lech < 0.1):
                    raise RuntimeError(f"{ten}: phần lưu sẵn không khớp mạng đầy đủ. Dừng lại, không huấn luyện.")
            Z[a:a + lo], F[a:a + lo] = z.cpu().numpy(), f.cpu().numpy()
            if (a // lo) % 40 == 0 or a + lo >= n:
                print(f"  {ten}: {min(a+lo, n):,}/{n:,} ảnh, {min(a+lo, n)/(time.time()-t0):.0f} ảnh/giây", flush=True)
    if not (np.isfinite(F).all() and all(np.isfinite(Z[i:i + 512]).all() for i in range(0, n, 512))):
        raise RuntimeError(f"{ten}: có giá trị vô hạn khi lưu float16.")
    Z.flush(); F.flush(); moc.remove(); xong.write_text(ma)


# ---------- Buoc 3: huan luyen ----------
def macro_f1(that, doan, w=None):
    w = np.ones(len(that)) if w is None else np.asarray(w, float)
    o = []
    for k in (0, 1):
        dung = w[(that == k) & (doan == k)].sum(); mau = w[that == k].sum() + w[doan == k].sum()
        o.append(2 * dung / mau if mau else 0.0)
    return float(np.mean(o))


def ten_luot(cach, mang, kieu, hat):
    return f"{cach}__{mang}__{kieu}__seed{hat}"


def cau_hinh_luot(c, cach, mang, kieu, hat, amp):
    return {"giao_thuc": 1, "ma_du_lieu": c["ma_du_lieu"], "che_do": c["che_do"], "cach_chia": cach, "mang": mang, "kieu": kieu, "seed": hat,
            "epochs": 15 if c["che_do"] == "day_du" else 2, "batch": 32, "head_lr": 1e-3, "backbone_lr": 1e-4, "weight_decay": 1e-4,
            "chon_epoch_theo": "val_macro_f1", "dino_ref": DINO_REF, "resnet_weights": "IMAGENET1K_V1", "amp": amp, "luu_san": "float16"}


class KhoAnh:
    """Dau vao da luu san cua mot mang, dua len GPU neu du cho."""

    def __init__(s, c, ten, tb):
        import torch
        s.ten, s.tb = ten, tb
        s.f = torch.from_numpy(np.load(c["TAM"] / f"{ten}_f.npy")).to(tb)
        Z = np.load(c["TAM"] / f"{ten}_z.npy", mmap_mode="r")
        s.z = Z
        if tb.type == "cuda" and torch.cuda.mem_get_info(tb)[0] > Z.nbytes + 3 * 2**30:
            s.z = torch.empty(Z.shape, dtype=torch.float16, device=tb)
            for a in range(0, len(Z), 1024):
                s.z[a:a + 1024] = torch.from_numpy(np.array(Z[a:a + 1024])).to(tb)

    def lay(s, kieu, i):
        import torch
        if kieu == "frozen":
            return s.f[i]
        if isinstance(s.z, np.ndarray):
            return torch.from_numpy(s.z[i.cpu().numpy()]).to(s.tb).float()
        return s.z[i].float()


def dung_mo_hinh(goc_mang, kieu, hat, tb):
    """Dau phan loai moi theo hat giong; phan duoi luon bat dau tu trong so tien huan luyen."""
    import torch
    from torch import nn
    random.seed(hat); torch.manual_seed(hat)
    dau = nn.Linear(goc_mang[3], 2).to(tb)
    if kieu == "frozen":
        return dau, dau, None
    duoi = copy.deepcopy(goc_mang[2]).to(tb).eval().requires_grad_(True)
    return nn.Sequential(duoi, dau), dau, duoi


def du_doan(mo, kho, kieu, vt, lo=256):
    import torch
    mo.eval(); ra = []
    with torch.no_grad():
        for a in range(0, len(vt), lo):
            ra.append(mo(kho.lay(kieu, vt[a:a + lo])).float().softmax(1)[:, 1].cpu())
    return torch.cat(ra).numpy()


def ghi_du_doan(p, bang, xs):
    ghi_csv(p, pd.DataFrame({"sha256": bang.sha256.values, "nhan_that": bang.nhan.map(NHAN).values, "du_doan": (xs > 0.5).astype(int), "p_hong": np.round(xs, 8)}))


def mot_luot(c, kho, goc_mang, cach, kieu, hat, tap, muc_luc):
    import torch
    tb, mang = kho.tb, kho.ten
    amp = tb.type == "cuda"
    ch = cau_hinh_luot(c, cach, mang, kieu, hat, amp)
    d = c["RA"] / ten_luot(cach, mang, kieu, hat); d.mkdir(parents=True, exist_ok=True)
    mo, dau, duoi = dung_mo_hinh(goc_mang, kieu, hat, tb)
    trong_so = lambda: {k: v.detach().cpu().clone() for k, v in mo.named_parameters()}

    def nap(ts):
        if set(ts) != {k for k, _ in mo.named_parameters()}:
            raise ValueError(f"{d.name}: trọng số đã lưu không khớp mô hình.")
        mo.load_state_dict(ts, strict=False)  # chi thieu thong ke BatchNorm, von khong doi

    T = {t: tap[(tap.cach == cach) & (tap.tap == t)] for t in ("train", "val", "test")}
    ngoai = muc_luc[muc_luc.bo == "mendeley"]
    vt = {t: torch.tensor(b.vt.values, device=tb) for t, b in T.items()}

    def thu_ngoai():
        if len(ngoai) and not (d / "du_doan_mendeley.csv").is_file():
            ghi_du_doan(d / "du_doan_mendeley.csv", ngoai, du_doan(mo, kho, kieu, torch.tensor(ngoai.index.values, device=tb)))

    if (d / "metrics.json").is_file():
        cu = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        if {**cu["cau_hinh"], "amp": amp} != ch or not (d / "du_doan_test.csv").is_file():
            raise ValueError(f"Lượt đã lưu khác cấu hình hoặc khác dữ liệu: {d}. Xóa thư mục này nếu muốn chạy lại.")
        if len(ngoai) and not (d / "du_doan_mendeley.csv").is_file():
            nap(torch.load(d / "best.pt", map_location="cpu", weights_only=True)["trong_so"])
            thu_ngoai(); print(f"{d.name}: đã xong từ trước, vừa thử thêm trên Mendeley", flush=True)
        return

    # moi tep la mot dong train, nen anh co nhieu ban sao xuat hien nhieu lan, nhu cach lam cua nhom
    tr = torch.tensor(np.repeat(T["train"].vt.values, T["train"].so_tep.values), device=tb)
    y = torch.tensor(np.repeat(T["train"].nhan.map(NHAN).values, T["train"].so_tep.values), device=tb)
    dem = torch.bincount(y, minlength=2).float()
    mat = torch.nn.CrossEntropyLoss(weight=len(y) / (2 * dem))
    nhom = [{"params": dau.parameters(), "lr": ch["head_lr"]}]
    if duoi is not None:
        nhom.append({"params": list(duoi.parameters()), "lr": ch["backbone_lr"]})
    toi_uu = torch.optim.AdamW(nhom, weight_decay=ch["weight_decay"])
    tl = torch.amp.GradScaler("cuda", enabled=amp)
    vy, vw = T["val"].nhan.map(NHAN).values, T["val"].so_tep.values
    dau_ep, tot, tot_ts, ls = 1, -1.0, None, []
    diem = d / "last.pt"
    if diem.is_file():
        s = torch.load(diem, map_location="cpu", weights_only=True)
        if s["cau_hinh"] == ch:
            nap(s["mo"]); toi_uu.load_state_dict(s["toi_uu"]); tl.load_state_dict(s["tl"])
            dau_ep, tot, tot_ts, ls = s["epoch"] + 1, s["tot"], s["tot_ts"], s["ls"]
            print(f"{d.name}: chạy tiếp từ epoch {dau_ep}", flush=True)
    for ep in range(dau_ep, ch["epochs"] + 1):
        t0 = time.time()
        th = torch.randperm(len(y), generator=torch.Generator().manual_seed(hat * 1000 + ep)).to(tb)
        dau.train(); tong = torch.zeros((), device=tb)
        for a in range(0, len(y), ch["batch"]):
            i = th[a:a + ch["batch"]]
            toi_uu.zero_grad(set_to_none=True)
            with torch.autocast(tb.type, dtype=torch.float16, enabled=amp):
                l = mat(mo(kho.lay(kieu, tr[i])), y[i])
            tl.scale(l).backward(); tl.step(toi_uu); tl.update()
            tong += l.detach() * len(i)
        f = macro_f1(vy, (du_doan(mo, kho, kieu, vt["val"]) > 0.5).astype(int), vw)
        if f > tot:
            tot, tot_ts = f, trong_so()
        ls.append({"epoch": ep, "train_loss": float(tong) / len(y), "val_macro_f1": f, "giay": round(time.time() - t0, 3)})
        if not math.isfinite(ls[-1]["train_loss"]):
            raise RuntimeError(f"{d.name}: loss không hữu hạn ở epoch {ep}")
        if duoi is not None:
            t = Path(str(diem) + ".part")
            torch.save({"cau_hinh": ch, "epoch": ep, "mo": trong_so(), "toi_uu": toi_uu.state_dict(), "tl": tl.state_dict(), "tot": tot, "tot_ts": tot_ts, "ls": ls}, t); t.replace(diem)
    nap(tot_ts)
    torch.save({"cau_hinh": ch, "trong_so": tot_ts}, d / "best.pt")
    xs = du_doan(mo, kho, kieu, vt["test"]); ty = T["test"].nhan.map(NHAN).values
    ghi_du_doan(d / "du_doan_test.csv", T["test"], xs); thu_ngoai()
    kq = {"macro_f1_test_rieng_tinh_theo_tep": macro_f1(ty, (xs > 0.5).astype(int), T["test"].so_tep.values), "macro_f1_test_rieng_moi_anh_mot_lan": macro_f1(ty, (xs > 0.5).astype(int))}
    ghi_json(d / "metrics.json", {"cau_hinh": ch, "val_macro_f1_tot_nhat": tot, "epoch_chon": max(ls, key=lambda e: e["val_macro_f1"])["epoch"], "ket_qua": kq, "so_tep_train": len(y),
                                  "lich_su": ls, "torch": str(torch.__version__), "thiet_bi": torch.cuda.get_device_name() if amp else "CPU"})
    diem.unlink(missing_ok=True)
    print(f"XONG {d.name} | {sum(e['giay'] for e in ls)/60:.1f} phút | val {tot:.4f} | test riêng (theo tệp) {kq['macro_f1_test_rieng_tinh_theo_tep']:.4f}", flush=True)


def buoc_chay(c, gpu):
    import torch
    tb = thiet_bi()
    muc_luc = pd.read_csv(c["TAM"] / "muc_luc.csv", dtype=str)
    tap = pd.read_csv(c["TAM"] / "tap.csv", dtype={"sha256": str})
    mang = MANG if gpu % 2 == 0 else MANG[::-1]   # hai GPU bat dau tu hai mang khac nhau, xong truoc thi lam giup
    khoa = c["TAM"] / "khoa"; khoa.mkdir(exist_ok=True)
    kho = goc_mang = None
    for ten, kieu, hat, cach in product(mang, KIEU[::-1], c["seeds"], CACH):
        if time.time() > c["han"]:
            print("Sắp hết giờ của phiên: không mở thêm lượt mới.", flush=True); return
        try:
            os.close(os.open(khoa / ten_luot(cach, ten, kieu, hat), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        if kho is None or kho.ten != ten:
            kho = goc_mang = None
            if tb.type == "cuda":
                torch.cuda.empty_cache()
            goc_mang, kho = tao_mang(ten), KhoAnh(c, ten, tb)
        mot_luot(c, kho, goc_mang, cach, kieu, hat, tap, muc_luc)


# ---------- Buoc 4: tong hop ----------
def mcnemar(b, k):
    n = b + k
    if n == 0:
        return 1.0
    g = math.lgamma(n + 1) - n * math.log(2)
    return min(1.0, 2 * math.fsum(math.exp(g - math.lgamma(i + 1) - math.lgamma(n - i + 1)) for i in range(min(b, k) + 1)))


def f1_nhieu(that, doan, W):
    """Macro-F1 cho nhieu bo trong so cung luc. that (n,), doan (n,), W (B, n)."""
    o = []
    for k in (0, 1):
        dung = W @ ((that == k) & (doan == k)).astype(float); mau = W @ (that == k).astype(float) + W @ (doan == k).astype(float)
        o.append(2 * dung / np.maximum(mau, 1e-12))
    return (o[0] + o[1]) / 2


def so_hai_cach(that, P, cum, w, lan=2000):
    """P[cach]: (so hat giong, n). Hieu Macro-F1 trung binh ba hat giong (goc - sach), khoang 95% bootstrap theo cum."""
    rng = np.random.default_rng(37)
    _, ma = np.unique(cum, return_inverse=True)
    k = ma.max() + 1
    W = rng.multinomial(k, np.full(k, 1 / k), size=lan).astype(float)[:, ma] * w
    W = np.vstack([w, W])
    f = {c: np.stack([f1_nhieu(that, p, W) for p in P[c]]) for c in CACH}
    h = 100 * (f["goc"].mean(0) - f["sach"].mean(0))
    return {"f1_goc": 100 * f["goc"][:, 0].mean(), "sd_goc": 100 * f["goc"][:, 0].std(ddof=1) if len(P["goc"]) > 1 else np.nan,
            "f1_sach": 100 * f["sach"][:, 0].mean(), "sd_sach": 100 * f["sach"][:, 0].std(ddof=1) if len(P["sach"]) > 1 else np.nan,
            "muc_tang": h[0], "ci_thap": np.percentile(h[1:], 2.5), "ci_cao": np.percentile(h[1:], 97.5)}, h


def buoc_tonghop(c):
    doc = lambda p: pd.read_csv(p, dtype={"sha256": str}).set_index("sha256")
    chung = pd.read_csv(c["DL"] / "test_chung.csv", dtype={"sha256": str})
    luot = {}
    for f in sorted(c["RA"].glob("*/metrics.json")):
        m = json.loads(f.read_text(encoding="utf-8")); h = m["cau_hinh"]
        if h["ma_du_lieu"] != c["ma_du_lieu"]:
            raise ValueError(f"Lượt {f.parent.name} thuộc bộ dữ liệu khác.")
        luot[h["cach_chia"], h["mang"], h["kieu"], h["seed"]] = (m, f.parent)
    print(f"Đã có {len(luot)}/{4*2*len(c['seeds'])} lượt")
    if not luot:
        return
    r1 = next(iter(luot.values()))[1]
    chung = chung[chung.sha256.isin(set(doc(r1 / "du_doan_test.csv").index))].reset_index(drop=True)  # chay thu chi co mot phan
    dd = chung[chung.dai_dien.astype(str) == "True"].reset_index(drop=True)
    MD = None
    if (c["DL"] / "mendeley.csv").is_file():
        MD = pd.read_csv(c["DL"] / "mendeley.csv", dtype=str).drop_duplicates("sha256").set_index("sha256")

    # (a) bang tung luot
    dong = []
    for (cach, mang, kieu, hat), (m, d) in sorted(luot.items()):
        t = doc(d / "du_doan_test.csv"); x = t.loc[chung.sha256]; y = t.loc[dd.sha256]
        r = {"cach_chia": cach, "mang": mang, "kieu": kieu, "seed": hat, "epoch_chon": m["epoch_chon"], "phut": sum(e["giay"] for e in m["lich_su"]) / 60,
             "test_rieng_theo_tep": m["ket_qua"]["macro_f1_test_rieng_tinh_theo_tep"], "test_chung_moi_cum_mot_anh": macro_f1(y.nhan_that.values, y.du_doan.values),
             "test_chung_moi_anh": macro_f1(x.nhan_that.values, x.du_doan.values), "test_chung_theo_tep": macro_f1(x.nhan_that.values, x.du_doan.values, chung.so_tep_test_goc.values)}
        if MD is not None and (d / "du_doan_mendeley.csv").is_file():
            e = doc(d / "du_doan_mendeley.csv"); co = MD.loc[e.index].loai_co_trong_train.values == "True"
            r["mendeley_loai_da_hoc"] = macro_f1(e.nhan_that.values[co], e.du_doan.values[co]); r["mendeley_tat_ca"] = macro_f1(e.nhan_that.values, e.du_doan.values)
        dong.append(r)
    bl = pd.DataFrame(dong); ghi_csv(c["RA"] / "bang_tung_luot.csv", bl)

    # (b) ro ri con sot: do giong nhau theo dac trung DINOv2 dong bang voi anh train gan nhat
    cos = None
    if (c["TAM"] / "DINOv2_f.npy").is_file():
        ml = pd.read_csv(c["TAM"] / "muc_luc.csv", dtype=str); tap = pd.read_csv(c["TAM"] / "tap.csv", dtype={"sha256": str})
        F = np.load(c["TAM"] / "DINOv2_f.npy"); F = F / np.linalg.norm(F, axis=1, keepdims=True)
        hoi = ml.index[ml.sha256.isin(set(chung.sha256)) | (ml.bo == "mendeley")].values
        cos = pd.DataFrame({"sha256": ml.sha256.values[hoi], "tu": np.where(ml.bo.values[hoi] == "mendeley", "mendeley", "test_chung")})
        for k in CACH:
            v = tap.vt[(tap.cach == k) & (tap.tap == "train")].values
            S = F[hoi] @ F[v].T
            cos[f"cos_train_{k}"], cos[f"anh_gan_nhat_{k}"] = S.max(1), ml.sha256.values[v[S.argmax(1)]]
        ghi_csv(c["RA"] / "ro_ri_con_sot_dinov2.csv", cos)
        cos = cos.set_index("sha256").cos_train_sach

    # (c) muc tang diem do anh trung, ghep cap tren cung anh test
    dong = []
    for mang, kieu in product(MANG, KIEU):
        hat = [s for s in c["seeds"] if all((k, mang, kieu, s) in luot for k in CACH)]
        if not hat:
            continue
        T = {k: [doc(luot[k, mang, kieu, s][1] / "du_doan_test.csv") for s in hat] for k in CACH}

        def them(ten, b, w, nguon=None):
            that = (nguon or T)["goc"][0].loc[b.sha256].nhan_that.values
            if len(b) < 10 or len(set(that)) < 2:
                return None
            P = {k: np.stack([t.loc[b.sha256].du_doan.values for t in (nguon or T)[k]]) for k in CACH}
            r, h = so_hai_cach(that, P, b.cum.values, np.asarray(w, float))
            g, s = P["goc"] == that, P["sach"] == that
            dong.append({"mang": mang, "kieu": kieu, "phep_so": ten, "so_hat_giong": len(hat), "so_anh": len(b), "so_cum": b.cum.nunique(), **r,
                         "mcnemar_p_tung_seed": " ".join(f"{mcnemar(int((a & ~e).sum()), int((~a & e).sum())):.3g}" for a, e in zip(g, s)) if ten.startswith("CHÍNH") else ""})
            return h

        them("CHÍNH: test chung, mỗi cụm một ảnh", dd, np.ones(len(dd)))
        them("test chung, theo tệp như nhóm đã chấm", chung, chung.so_tep_test_goc)
        ro = dd[dd.ro_ri_train_goc != "khong"]; ko = dd[dd.ro_ri_train_goc == "khong"]
        a = them("  chỉ ảnh có bản liên quan trong train gốc", ro, np.ones(len(ro)))
        b = them("  chỉ ảnh không có bản liên quan (đối chứng)", ko, np.ones(len(ko)))
        if a is not None and b is not None:  # hai nhom cum roi nhau nen hai chuoi bootstrap doc lap
            h = a - np.r_[b[0], np.random.default_rng(38).permutation(b[1:])]
            dong.append({"mang": mang, "kieu": kieu, "phep_so": "  hiệu của hai dòng trên", "so_hat_giong": len(hat), "so_anh": len(dd), "so_cum": dd.cum.nunique(),
                         "muc_tang": h[0], "ci_thap": np.percentile(h[1:], 2.5), "ci_cao": np.percentile(h[1:], 97.5)})
        for muc in MUC_RO[:3]:
            e = dd[dd.ro_ri_train_goc == muc]; them(f"    riêng mức {muc}", e, np.ones(len(e)))
        if cos is not None:
            for ng in (0.98, 0.95, 0.90):
                e = dd[cos.reindex(dd.sha256).values < ng]; them(f"  bỏ ảnh có cos DINOv2 với train sạch ≥ {ng}", e, np.ones(len(e)))
        if MD is not None and all((luot[k, mang, kieu, s][1] / "du_doan_mendeley.csv").is_file() for k in CACH for s in hat):
            G = {k: [doc(luot[k, mang, kieu, s][1] / "du_doan_mendeley.csv") for s in hat] for k in CACH}
            e = MD.loc[G["goc"][0].index].reset_index()
            e = e[e.loai_co_trong_train == "True"]; them("bộ độc lập Mendeley, loại quả đã học", e, np.ones(len(e)), G)
    if dong:
        b = pd.DataFrame(dong); ghi_csv(c["RA"] / "bang_muc_tang_diem.csv", b)
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60); pd.set_option("display.max_columns", 30)
        print("\nMức tăng điểm = Macro-F1 học trên cách chia gốc trừ Macro-F1 học trên cách chia sạch, cùng ảnh test (điểm %):")
        print(b[["mang", "kieu", "phep_so", "so_anh", "f1_goc", "f1_sach", "muc_tang", "ci_thap", "ci_cao"]].round(2).to_string(index=False))
    print("\nTừng lượt:"); print(bl.round(4).to_string(index=False))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("buoc", choices=["anh", "mang", "chay", "tonghop"]); a.add_argument("--cau_hinh", required=True)
    a.add_argument("--mang", choices=MANG); a.add_argument("--gpu", type=int, default=0); a = a.parse_args()
    c = doc_cau_hinh(a.cau_hinh)
    {"anh": lambda: buoc_anh(c), "mang": lambda: buoc_mang(c, a.mang), "chay": lambda: buoc_chay(c, a.gpu), "tonghop": lambda: buoc_tonghop(c)}[a.buoc]()
