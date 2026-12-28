# DG37, goi C+D - huan luyen 80 luot: 10 cap chia x 2 tap train x 4 cau hinh. Moi mang deu hoc toan bo.
#   r18_2_tho   ResNet18, 2 lop, KHONG tang cuong, toc do hoc khong doi (y nhu cau hinh "toan mang" cua Goi 1: cau noi voi bai cu)
#   r18_2_tc    ResNet18, 2 lop, co tang cuong va lich hoc
#   r18_24_tc   ResNet18, 24 lop (12 loai qua x tuoi/hong), co tang cuong va lich hoc
#   cnx_24_tc   ConvNeXt-Tiny, 24 lop, co tang cuong va lich hoc
# Moi buoc chi doi mot thu. Ke hoach da khoa: 1_du_lieu/KE_HOACH_GOI_CD.md. Dung lai phan doc anh cua dg37_huan_luyen.py. Luon giu mo hinh o epoch cuoi.
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_huan_luyen as hl

CAU_HINH = {"cnx_24_tc": ("ConvNeXt-Tiny", 24, True), "r18_24_tc": ("ResNet18", 24, True), "r18_2_tc": ("ResNet18", 2, True), "r18_2_tho": ("ResNet18", 2, False)}      # xep theo do nang giam dan
SO_CAP, BEN = 10, (1, 2)
EPOCH, BATCH, LR_DAU, LR_THAN, WD, LAM_NONG = int(os.environ.get("DG37_EPOCH", 15)), int(os.environ.get("DG37_LO", 32)), 1e-3, 1e-4, 1e-4, 1          # bien moi truong chi de thu tren may
CAT, TI_LE, GOC, MAU = (.5, 1.0), (3 / 4, 4 / 3), 30.0, .2          # tang cuong: giu 50-100% dien tich, ti le canh, xoay toi da 30 do, do sang/tuong phan/bao hoa +-20%; lat ngang 50%
LOAI12 = ("Apple", "Banana", "BellPepper", "BitterGourd", "Carrot", "Cucumber", "Mango", "Okra", "Orange", "Potato", "Strawberry", "Tomato")


def ma_tep(p):
    return hashlib.sha256(Path(p).read_text(encoding="utf-8").rstrip().encode()).hexdigest()[:16]


def nhan_lop(nd, so_lop):
    """2 lop: tuoi 0, hong 1. 24 lop: 2 x so thu tu loai qua + (0 tuoi, 1 hong)."""
    h = (nd.nhan == "Rotten").astype(int).values
    return h if so_lop == 2 else 2 * nd.loai.map({t: i for i, t in enumerate(LOAI12)}).astype(int).values + h


def ds_luot(so_cap):
    """Het cap chia nay moi sang cap chia sau: dung giua chung thi cac cap dau van tron ven."""
    return [(k, c, b) for k in range(so_cap) for c in CAU_HINH for b in BEN]


ten_luot = lambda k, c, b: f"cap{k:02d}__{c}__train{b}"


def lap_muc_luc(c):
    nd = pd.read_csv(c["DL"] / "anh.csv", dtype=str); return nd[["sha256", "bo", "tep", "loai", "nhan"]], pd.DataFrame({"cach": [], "tap": []})


class Kho:
    """Anh 224 x 224 dua thang len GPU; tang cuong cung lam tren GPU."""

    def __init__(s, c, tb):
        import torch
        X = np.load(c["TAM"] / "anh.npy", mmap_mode="r"); s.tb = tb; s.x = torch.empty(X.shape, dtype=torch.uint8, device=tb)
        for a in range(0, len(X), 1024):
            s.x[a:a + 1024] = torch.from_numpy(np.array(X[a:a + 1024])).to(tb)
        s.tbinh, s.dlech = (torch.tensor(v, device=tb).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))

    def lay(s, i, g=None):
        """g = bo sinh so ngau nhien thi co tang cuong."""
        import torch
        x = s.x[i].permute(0, 3, 1, 2).float().div(255)
        if g is not None:
            x = tang_cuong(x, g)
        return ((x - s.tbinh) / s.dlech).contiguous(memory_format=torch.channels_last)


def tang_cuong(x, g):
    import torch
    n, tb = len(x), x.device; u = lambda a, b, k=n: torch.rand(k, device=tb, generator=g) * (b - a) + a
    dt, tl = u(*CAT), torch.exp(u(math.log(TI_LE[0]), math.log(TI_LE[1]))); w, h = (torch.sqrt(dt * tl)).clamp(max=1), (torch.sqrt(dt / tl)).clamp(max=1); cx, cy = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h); r = u(-GOC, GOC) * math.pi / 180; lat = torch.where(torch.rand(n, device=tb, generator=g) < .5, -1.0, 1.0)
    c, s = torch.cos(r), torch.sin(r); M = torch.stack([torch.stack([c * w * lat, -s * h, cx], 1), torch.stack([s * w * lat, c * h, cy], 1)], 1)
    x = torch.nn.functional.grid_sample(x, torch.nn.functional.affine_grid(M, x.shape, align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)
    v = lambda: u(1 - MAU, 1 + MAU).view(-1, 1, 1, 1); x = (x * v()).clamp(0, 1); xam = lambda z: (z * torch.tensor([.299, .587, .114], device=tb).view(1, 3, 1, 1)).sum(1, keepdim=True)
    tb_ = xam(x).mean((2, 3), keepdim=True); x = (tb_ + (x - tb_) * v()).clamp(0, 1); y = xam(x); return (y + (x - y) * v()).clamp(0, 1)


def dung_mang(mang, so_lop, hat, tb):
    import torch
    from torch import nn
    import torchvision.models as tv
    gia = bool(os.environ.get("DG37_TRONG_SO_GIA")); random.seed(hat); torch.manual_seed(hat)          # trong so gia: chi de thu tren may khong tai duoc trong so
    if mang == "ResNet18":
        m = tv.resnet18(weights=None if gia else tv.ResNet18_Weights.IMAGENET1K_V1); torch.manual_seed(hat); m.fc = dau = nn.Linear(m.fc.in_features, so_lop)
    else:
        m = tv.convnext_tiny(weights=None if gia else tv.ConvNeXt_Tiny_Weights.IMAGENET1K_V1); torch.manual_seed(hat); m.classifier[2] = dau = nn.Linear(m.classifier[2].in_features, so_lop)
    m = m.to(tb, memory_format=torch.channels_last); d = {id(p) for p in dau.parameters()}; return m, [p for p in m.parameters() if id(p) in d], [p for p in m.parameters() if id(p) not in d]


def hoc(ch, kho, tr, y, hat, so_buoc=None):
    """Hoc het EPOCH, hoac chi so_buoc buoc de do toc do. Tra ve (mang, lich su) hoac so anh moi giay."""
    import torch
    mang, K, tc = CAU_HINH[ch]; tb = kho.tb; amp = tb.type == "cuda"; m, dau, than = dung_mang(mang, K, hat, tb); dem = torch.bincount(y, minlength=K).float()
    if (dem == 0).any():
        raise RuntimeError("Có lớp không có ảnh train.")
    mat = torch.nn.CrossEntropyLoss(weight=len(y) / (K * dem)); tu = torch.optim.AdamW([{"params": dau, "lr": LR_DAU}, {"params": than, "lr": LR_THAN}], weight_decay=WD); tl = torch.amp.GradScaler("cuda", enabled=amp)
    moi, tong_buoc = math.ceil(len(y) / BATCH), math.ceil(len(y) / BATCH) * EPOCH; nong = LAM_NONG * moi; he = (lambda b: (b + 1) / nong if b < nong else .5 * (1 + math.cos(math.pi * (b - nong) / max(tong_buoc - nong, 1)))) if tc else (lambda b: 1.0); lich = torch.optim.lr_scheduler.LambdaLR(tu, he)
    g = torch.Generator(device=tb).manual_seed(hat * 7 + 1) if tc else None; ls = []; m.train(); gio, dem_b = None, 0

    def buoc(i):
        tu.zero_grad(set_to_none=True)
        with torch.autocast(tb.type, dtype=torch.float16, enabled=amp):
            l = mat(m(kho.lay(tr[i], g)), y[i])
        tl.scale(l).backward(); tl.step(tu); tl.update(); return l.detach()
    if so_buoc:
        bo = 10 if amp else 1                                              # may buoc dau de lam nong, khong tinh gio
        for b in range(so_buoc + bo):
            if b == bo:
                torch.cuda.synchronize() if amp else None; gio = time.time()
            l = buoc(torch.randint(len(y), (BATCH,), device=tb))
        torch.cuda.synchronize() if amp else None
        if not math.isfinite(float(l)):
            raise RuntimeError(f"{ch}: loss không hữu hạn khi đo tốc độ.")
        return so_buoc * BATCH / (time.time() - gio)
    for ep in range(1, EPOCH + 1):
        t0 = time.time(); th = torch.randperm(len(y), generator=torch.Generator().manual_seed(hat * 1000 + ep)).to(tb); tong = torch.zeros((), device=tb)
        for a in range(0, len(y), BATCH):
            i = th[a:a + BATCH]
            if len(i) >= 2:                                                 # BatchNorm can it nhat 2 anh
                tong += buoc(i) * len(i)
            lich.step()
        ls.append({"epoch": ep, "train_loss": float(tong) / len(y), "giay": round(time.time() - t0, 2)})
        if not math.isfinite(ls[-1]["train_loss"]):
            raise RuntimeError(f"loss không hữu hạn ở epoch {ep}")
    return m, ls


def du_doan(m, kho, vt, lo=256):
    import torch
    m.eval(); ra = []
    with torch.no_grad():
        for a in range(0, len(vt), lo):
            with torch.autocast(kho.tb.type, dtype=torch.float16, enabled=kho.tb.type == "cuda"):
                z = m(kho.lay(vt[a:a + lo]))
            ra.append(z.float().softmax(1).cpu())
    return torch.cat(ra).numpy()


def cau_hinh_luot(c, k, ch, b):
    mang, K, tc = CAU_HINH[ch]
    return {"giao_thuc": "goi_cd", "ma_goi": c["ma_goi"], "ma_chia": c["ma_chia"], "ma_ke_hoach": c["ma_ke_hoach"], "ma_nguon": c["ma_nguon"], "che_do": c["che_do"], "cap": k, "train": b, "cau_hinh": ch, "mang": mang, "so_lop": K, "tang_cuong": tc, "seed": 3000 + k, "epochs": EPOCH, "batch": BATCH, "head_lr": LR_DAU, "backbone_lr": LR_THAN, "weight_decay": WD, "trong_so": "IMAGENET1K_V1", "chon_epoch_theo": "epoch cuoi"}


def mot_luot(c, kho, nd, Z, k, ch, b):
    import torch
    d = c["RA"] / ten_luot(k, ch, b); d.mkdir(parents=True, exist_ok=True); h = cau_hinh_luot(c, k, ch, b); t0 = time.time(); tb = kho.tb; nhan = torch.tensor(nhan_lop(nd, h["so_lop"]), device=tb); tr = torch.tensor(Z[f"{k:02d}__{b}"].astype(np.int64), device=tb); te = Z[f"{k:02d}__test"].astype(np.int64)
    m, ls = hoc(ch, kho, tr, nhan[tr], h["seed"]); p = du_doan(m, kho, torch.tensor(te, device=tb))
    if not np.isfinite(p).all():
        raise RuntimeError(f"{d.name}: dự đoán có giá trị không hữu hạn.")
    dung = float((p.argmax(1) == nhan_lop(nd, h["so_lop"])[te]).mean()); np.savez_compressed(d / "du_doan.npz", doan=p.argmax(1).astype(np.uint8), p=p.astype(np.float16))
    hl.ghi_json(d / "metrics.json", {"cau_hinh": h, "so_anh_train": len(tr), "lich_su": ls, "ti_le_dung_test": round(dung, 5), "giay_ca_luot": round(time.time() - t0, 1), "torch": str(torch.__version__), "thiet_bi": torch.cuda.get_device_name() if tb.type == "cuda" else "CPU"})
    print(f"XONG {d.name} | {(time.time() - t0) / 60:.1f} phút | loss cuối {ls[-1]['train_loss']:.4f} | đúng {100 * dung:.1f}% ảnh test", flush=True)


def _mo(c):
    import torch
    tb = hl.thiet_bi(); torch.backends.cudnn.benchmark = True; return tb, pd.read_csv(c["TAM"] / "muc_luc.csv", dtype=str), np.load(c["chia"]), Kho(c, tb)


def da_xong(c, k, ch, b):
    d = c["RA"] / ten_luot(k, ch, b)
    if not ((d / "metrics.json").is_file() and (d / "du_doan.npz").is_file()):
        return False
    if json.loads((d / "metrics.json").read_text(encoding="utf-8"))["cau_hinh"] != cau_hinh_luot(c, k, ch, b):
        raise ValueError(f"Lượt đã lưu khác cấu hình hoặc khác dữ liệu: {d}. Gỡ kết quả cũ khỏi Input rồi chạy lại.")
    return True


def buoc_do(c, gpu):
    """Chay vai chuc buoc cua moi cau hinh: loi thi lo ngay, va uoc tinh gio."""
    import torch
    tb, nd, Z, kho = _mo(c); toc = {}
    for ch in CAU_HINH:
        tr = torch.tensor(Z["00__1"].astype(np.int64), device=tb); y = torch.tensor(nhan_lop(nd, CAU_HINH[ch][1]), device=tb)[tr]; toc[ch] = hoc(ch, kho, tr, y, 0, 100 if tb.type == "cuda" else 2)
    n = np.mean([len(Z[f"{k:02d}__{b}"]) for k in range(SO_CAP) for b in BEN]); giay = {ch: n * EPOCH / v + 25 for ch, v in toc.items()}; hl.ghi_json(c["TAM"] / "uoc_tinh.json", {"toc_do": toc, "giay_moi_luot": giay})
    print("Tốc độ đo được (ảnh/giây):", {k: round(v) for k, v in toc.items()}); print("Ước tính mỗi lượt (phút):", {k: round(float(v) / 60, 1) for k, v in giay.items()}, flush=True)


def buoc_chay(c, gpu):
    tb, nd, Z, kho = _mo(c); khoa = c["TAM"] / "khoa"; khoa.mkdir(exist_ok=True); g = json.loads((c["TAM"] / "uoc_tinh.json").read_text(encoding="utf-8"))["giay_moi_luot"]
    for k, ch, b in ds_luot(c["so_cap"]):
        if da_xong(c, k, ch, b):
            continue
        if time.time() + 1.15 * g[ch] > c["han"]:
            print(f"Sắp hết giờ của phiên, không mở lượt {ten_luot(k, ch, b)}.", flush=True); return
        try:
            os.close(os.open(khoa / ten_luot(k, ch, b), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        mot_luot(c, kho, nd, Z, k, ch, b)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("buoc", choices=["anh", "do", "chay"]); a.add_argument("--cau_hinh", required=True); a.add_argument("--gpu", type=int, default=0); a = a.parse_args(); c = hl.doc_cau_hinh(a.cau_hinh); hl.lap_muc_luc = lap_muc_luc
    {"anh": lambda: hl.buoc_anh(c), "do": lambda: buoc_do(c, a.gpu), "chay": lambda: buoc_chay(c, a.gpu)}[a.buoc]()
