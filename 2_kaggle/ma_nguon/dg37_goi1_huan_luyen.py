# DG37, Goi 1 - huan luyen. Dung lai phan doc anh va phan than mang cua dg37_huan_luyen.py (notebook 2), them ResNet18 hoc toan mang.
# Khac notebook 2: khong co tap val, luon giu mo hinh o epoch cuoi; moi cap chia mot hat giong; luu xac suat cho moi anh.
import argparse, hashlib, json, math, os, random, sys, time
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_huan_luyen as hl
from dg37_goi1_phan_tich import BEN_A, BEN_ABC, CH5, CHA

EPOCH = int(os.environ.get("DG37_EPOCH", 15))                     # bien moi truong chi de thu tren may; Kaggle luon la 15
SO_THU = int(os.environ.get("DG37_SO_THU", 256))
BATCH, LR_DAU, LR_THAN, WD = 32, 1e-3, 1e-4, 1e-4                 # y nhu notebook 2


def danh_sach_luot(c):
    """Thu tu chay: het cap 0 roi den cap 1..., de neu dung giua chung thi cac cap dau van tron ven."""
    a = [("abc", k, b, *x.split()) for k in range(c["so_cap"]) for x in CH5 for b in BEN_ABC]
    return a + [("A", k, b, *x.split()) for k in range(c["so_phan_A"]) for x in CHA for b in BEN_A]


def ten_luot(n, k, b, mang, kieu):
    return f"{n}__{k:02d}__{b}__{mang}__{kieu}"


def lap_muc_luc(c):
    nd = pd.read_csv(c["DL"] / "anh.csv", dtype=str); Z = np.load(c["DL"] / "chia.npz"); cham = pd.read_csv(c["DL"] / "cham.csv", keep_default_na=False)
    tr = {k: Z[k] for k in Z.files if not k.startswith("test__")}; tr = {k: v for k, v in tr.items() if int(k.split("__")[1]) < c["so_cap" if k.startswith("abc") else "so_phan_A"]}
    cham = cham[np.where(cham.nhom == "abc", cham.cap < c["so_cap"], cham.cap < c["so_phan_A"])]
    if c["che_do"] == "thu":                                         # chay thu: vai tram anh, giu du moi loai luot
        thu = pd.Series([hashlib.sha256(s.encode()).hexdigest() for s in nd.sha256]).rank().values
        tr = {k: np.sort(v[np.argsort(thu[v])[:SO_THU]]) for k, v in tr.items()}; cham = cham.assign(_t=thu[cham.vt]).sort_values("_t").groupby(["nhom", "cap", "muc"]).head(60).sort_index()
    dung = np.unique(np.concatenate([*tr.values(), cham.vt.values])) if c["che_do"] == "thu" else np.arange(len(nd))
    noi = np.full(len(nd), -1); noi[dung] = np.arange(len(dung))
    np.savez_compressed(c["TAM"] / "train.npz", **{k: noi[v] for k, v in tr.items()}); np.save(c["RA"] / "thu_tu_anh.npy", dung.astype(np.int32)); cham.to_csv(c["TAM"] / "cham.csv", index=False)
    can = nd.iloc[dung][["sha256", "bo", "tep", "loai", "nhan"]].reset_index(drop=True)
    return can, pd.DataFrame({"cach": [], "tap": []})


class KhoDiem:
    """Anh 224x224 dua thang len GPU, cho mang hoc toan bo."""

    def __init__(s, c, tb):
        import torch
        X = np.load(c["TAM"] / "anh.npy", mmap_mode="r"); s.ten, s.tb = "diem", tb
        s.x = torch.empty(X.shape, dtype=torch.uint8, device=tb)
        for a in range(0, len(X), 1024):
            s.x[a:a + 1024] = torch.from_numpy(np.array(X[a:a + 1024])).to(tb)
        s.tbinh, s.dlech = (torch.tensor(v, device=tb).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))

    def lay(s, kieu, i):
        import torch
        return ((s.x[i].permute(0, 3, 1, 2).float().div(255) - s.tbinh) / s.dlech).contiguous(memory_format=torch.channels_last)


def dung_mo_hinh(goc_mang, kieu, hat, tb):
    if kieu != "toan_mang":
        return hl.dung_mo_hinh(goc_mang, kieu, hat, tb)
    import copy, torch
    from torch import nn
    random.seed(hat); torch.manual_seed(hat)
    dau = nn.Linear(goc_mang[3], 2).to(tb); than = copy.deepcopy(goc_mang[0]).to(tb, memory_format=torch.channels_last).requires_grad_(True)
    return nn.Sequential(than, dau), dau, than


def dat_che_do(mo, dau, kieu):
    """toan_mang: BatchNorm cap nhat nhu thuong. Hai kieu kia: nhu notebook 2, chi lop dau o che do train, BatchNorm giu nguyen."""
    if kieu == "toan_mang":
        mo.train()
    else:
        mo.eval(); dau.train()


def hoc(mo, dau, than, kho, kieu, tr, y, hat, so_buoc=None):
    """Hoc EPOCH luot (hoac so_buoc buoc, de do toc do). Tra ve lich su."""
    import torch
    tb = kho.tb; amp = tb.type == "cuda"; dem = torch.bincount(y, minlength=2).float()
    mat = torch.nn.CrossEntropyLoss(weight=len(y) / (2 * dem)); nhom = [{"params": dau.parameters(), "lr": LR_DAU}]
    if than is not None:
        nhom.append({"params": list(than.parameters()), "lr": LR_THAN})
    toi_uu = torch.optim.AdamW(nhom, weight_decay=WD); tl = torch.amp.GradScaler("cuda", enabled=amp); ls = []; dat_che_do(mo, dau, kieu)
    if so_buoc:
        gio = None
        for b in range(so_buoc + 10):                                 # 10 buoc dau de lam nong, khong tinh gio
            if b == 10:
                torch.cuda.synchronize() if amp else None; gio = time.time()
            i = torch.randint(len(y), (BATCH,), device=tb); toi_uu.zero_grad(set_to_none=True)
            with torch.autocast(tb.type, dtype=torch.float16, enabled=amp):
                l = mat(mo(kho.lay(kieu, tr[i])), y[i])
            tl.scale(l).backward(); tl.step(toi_uu); tl.update()
        torch.cuda.synchronize() if amp else None
        return so_buoc * BATCH / (time.time() - gio)
    for ep in range(1, EPOCH + 1):
        t0 = time.time(); th = torch.randperm(len(y), generator=torch.Generator().manual_seed(hat * 1000 + ep)).to(tb); tong = torch.zeros((), device=tb)
        for a in range(0, len(y), BATCH):
            i = th[a:a + BATCH]
            if kieu == "toan_mang" and len(i) < 2:                    # BatchNorm can it nhat 2 anh
                continue
            toi_uu.zero_grad(set_to_none=True)
            with torch.autocast(tb.type, dtype=torch.float16, enabled=amp):
                l = mat(mo(kho.lay(kieu, tr[i])), y[i])
            tl.scale(l).backward(); tl.step(toi_uu); tl.update(); tong += l.detach() * len(i)
        ls.append({"epoch": ep, "train_loss": float(tong) / len(y), "giay": round(time.time() - t0, 3)})
        if not math.isfinite(ls[-1]["train_loss"]):
            raise RuntimeError(f"loss không hữu hạn ở epoch {ep}")
    return ls


def mot_luot(c, kho, goc_mang, luot, T, nhan):
    import torch
    n, k, b, mang, kieu = luot; tb = kho.tb; hat = (1000 if n == "abc" else 2000) + k
    ch = {"giao_thuc": "goi1", "ma_goi": c["ma_goi"], "ma_ke_hoach": c["ma_ke_hoach"], "che_do": c["che_do"], "nhom": n, "cap": k, "ben": b, "mang": mang, "kieu": kieu, "seed": hat, "epochs": EPOCH, "batch": BATCH, "head_lr": LR_DAU, "backbone_lr": LR_THAN, "weight_decay": WD,
          "chon_epoch_theo": "epoch cuoi", "dino_ref": hl.DINO_REF, "resnet_weights": "IMAGENET1K_V1"}
    d = c["RA"] / ten_luot(*luot); d.mkdir(parents=True, exist_ok=True)
    if (d / "metrics.json").is_file():
        cu = json.loads((d / "metrics.json").read_text(encoding="utf-8"))["cau_hinh"]
        if cu != ch or not (d / "du_doan.npy").is_file():
            raise ValueError(f"Lượt đã lưu khác cấu hình hoặc khác dữ liệu: {d}. Xóa thư mục này nếu muốn chạy lại.")
        return
    t0 = time.time(); tr = torch.tensor(T[f"{n}__{k:02d}__{b}"], device=tb); y = nhan[tr]
    mo, dau, than = dung_mo_hinh(goc_mang, kieu, hat, tb); ls = hoc(mo, dau, than, kho, kieu, tr, y, hat)
    p = hl.du_doan(mo, kho, kieu, torch.arange(len(nhan), device=tb))
    if not np.isfinite(p).all():
        raise RuntimeError(f"{d.name}: dự đoán có giá trị không hữu hạn.")
    np.save(d / "du_doan.npy", p.astype(np.float32)); torch.save({"cau_hinh": ch, "trong_so": {a: (v.half() if v.is_floating_point() else v).cpu() for a, v in mo.state_dict().items()}}, d / "mo_hinh.pt")
    hl.ghi_json(d / "metrics.json", {"cau_hinh": ch, "so_anh_train": len(y), "lich_su": ls, "giay_ca_luot": round(time.time() - t0, 1), "torch": str(torch.__version__), "thiet_bi": torch.cuda.get_device_name() if tb.type == "cuda" else "CPU"})
    print(f"XONG {d.name} | {(time.time()-t0)/60:.1f} phút | loss cuối {ls[-1]['train_loss']:.4f}", flush=True)


def _kho(c, ten, tb):
    import torch
    if tb.type == "cuda":
        torch.cuda.empty_cache(); torch.backends.cudnn.benchmark = True      # kich thuoc anh co dinh nen chon san cach tinh nhanh nhat
    return (hl.tao_mang("ResNet18"), KhoDiem(c, tb)) if ten == "diem" else (hl.tao_mang(ten), hl.KhoAnh(c, ten, tb))


def buoc_do(c):
    """Do toc do that cua tung cau hinh, roi uoc tinh gio cho ca lan chay chinh thuc."""
    import torch
    tb = hl.thiet_bi(); nd = pd.read_csv(c["TAM"] / "muc_luc.csv", dtype=str); y = torch.tensor((nd.nhan == "Rotten").astype(int).values, device=tb); tr = torch.arange(len(y), device=tb); toc = {}
    for ten, KIEU in (("DINOv2", ("frozen", "finetune")), ("ResNet18", ("frozen", "finetune")), ("diem", ("toan_mang",))):
        goc, kho = _kho(c, ten, tb)
        for kieu in KIEU:
            mo, dau, than = dung_mo_hinh(goc, kieu, 0, tb); m = "ResNet18" if ten == "diem" else ten
            toc[f"{m} {kieu}"] = hoc(mo, dau, than, kho, kieu, tr, y, 0, 150 if tb.type == "cuda" else 3)
        goc = kho = None
    Z = np.load(c["DL"] / "chia.npz"); giay = {"abc": 0.0, "A": 0.0}
    for n, k, b, mang, kieu in danh_sach_luot({"so_cap": 10, "so_phan_A": 10}):
        giay[n] += len(Z[f"{n}__{k:02d}__{b}"]) * EPOCH / toc[f"{mang} {kieu}"] + 15
    print("Tốc độ đo được (ảnh/giây):", {k: round(v) for k, v in toc.items()}); hl.ghi_json(c["TAM"] / "uoc_tinh.json", {"toc_do": toc, "giay": giay})


def buoc_chay(c, gpu):
    tb = hl.thiet_bi(); import torch
    nd = pd.read_csv(c["TAM"] / "muc_luc.csv", dtype=str); nhan = torch.tensor((nd.nhan == "Rotten").astype(int).values, device=tb); Z = np.load(c["TAM"] / "train.npz"); T = {k: Z[k].astype(np.int64) for k in Z.files}
    kho_cua = lambda l: "diem" if l[4] == "toan_mang" else l[3]
    thu_tu = (("diem", "DINOv2", "ResNet18") if gpu % 2 == 0 else ("DINOv2", "ResNet18", "diem"))       # GPU 0 lam mang hoc toan bo truoc, GPU 1 lam phan con lai roi sang giup
    DS = danh_sach_luot(c); khoa = c["TAM"] / "khoa"; khoa.mkdir(exist_ok=True); dang = None
    for ten in thu_tu:
        for l in [x for x in DS if kho_cua(x) == ten]:
            if time.time() > c["han"]:
                print("Sắp hết giờ của phiên: không mở thêm lượt mới.", flush=True); return
            try:
                os.close(os.open(khoa / ten_luot(*l), os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            if dang != ten and not (c["RA"] / ten_luot(*l) / "metrics.json").is_file():
                goc = kho = None; goc, kho = _kho(c, ten, tb); dang = ten
            if dang != ten:                                            # luot da co san: chi kiem cau hinh
                kho = type("K", (), {"tb": tb})(); goc = None
            mot_luot(c, kho, goc, l, T, nhan)


def buoc_langgieng(c):
    """Anh train gan nhat theo dac trung DINOv2 dong bang, cho tung anh dem cham va tung tap train."""
    F = np.load(c["TAM"] / "DINOv2_f.npy"); F = F / np.linalg.norm(F, axis=1, keepdims=True); Z = np.load(c["TAM"] / "train.npz"); vt = np.load(c["RA"] / "thu_tu_anh.npy"); noi = {v: i for i, v in enumerate(vt.tolist())}
    q = pd.read_csv(c["TAM"] / "cham.csv", keep_default_na=False); ra = []
    for k in Z.files:
        n, cap, b = k.split("__"); g = q[(q.nhom == n) & (q.cap == int(cap))]; h = np.array([noi[v] for v in g.vt]); tr = Z[k]; S = F[h] @ F[tr].T; j = S.argmax(1)
        ra.append(pd.DataFrame({"nhom": n, "cap": int(cap), "ben": b, "vt": g.vt.values, "vt_gan_nhat": vt[tr[j]], "cos": S[np.arange(len(h)), j].round(5)}))
    hl.ghi_csv(c["RA"] / "lang_gieng.csv", pd.concat(ra, ignore_index=True))


def buoc_tonghop(c):
    import dg37_goi1_phan_tich as pt
    ds = [ten_luot(*l) for l in danh_sach_luot(c)]; co = [d for d in ds if (c["RA"] / d / "metrics.json").is_file()]; print(f"Đã có {len(co)}/{len(ds)} lượt")
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    if co:
        pt.in_ra(pt.chay(c["DL"], c["RA"], lan=pt.B if c["che_do"] == "day_du" else 300))


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("buoc", choices=["anh", "mang", "do", "chay", "langgieng", "tonghop"]); a.add_argument("--cau_hinh", required=True)
    a.add_argument("--mang", choices=hl.MANG); a.add_argument("--gpu", type=int, default=0); a = a.parse_args(); c = hl.doc_cau_hinh(a.cau_hinh); hl.lap_muc_luc = lap_muc_luc
    {"anh": lambda: hl.buoc_anh(c), "mang": lambda: hl.buoc_mang(c, a.mang), "do": lambda: buoc_do(c), "chay": lambda: buoc_chay(c, a.gpu), "langgieng": lambda: buoc_langgieng(c), "tonghop": lambda: buoc_tonghop(c)}[a.buoc]()
