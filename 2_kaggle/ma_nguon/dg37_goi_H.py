# DG37, goi H - 80 luot huan luyen them. Ke hoach da khoa: 1_du_lieu/KE_HOACH_GOI_H.md
#   H1  cach chia GOC cua bo A va bo B: 5 lan chia doi x 2 tap (co / khong co anh ho hang) va 5 hat giong tren train nguyen ban; ResNet18, MobileNetV2; 15 epoch        60 luot
#   H2  Thi nghiem 3, ResNet18 24 lop, hoc 45 epoch, co tap kiem dinh sach                                                                                          20 luot
# Dung lai cach hoc moi va kho anh cua goi C+D, MobileNetV2 cua goi G. Khong sua cac tep do.
import argparse, json, math, os, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_goi_cd as cd
import dg37_goi_G as gg
import dg37_huan_luyen as hl

MANG, BO, SO_DOI, SO_CAP, LAU = ("ResNet18", "MobileNetV2"), ("A", "B"), 5, 10, 3          # H2 hoc LAU x 15 epoch


def ds_luot(so_doi, so_cap):
    """(phan, bo hoac cap chia, lan, mang, tap). H1 xong het moi sang H2; trong H1 xong lan chia doi nay moi sang lan sau."""
    return [("H1", b, r, m, t) for r in range(so_doi) for b in BO[::-1] for m in MANG for t in ("1", "2", "goc")] + [("H2", "TN3", k, "ResNet18", t) for k in range(so_cap) for t in ("1", "2")]


ten_luot = lambda p, b, r, m, t: f"{p}__{b}{r:02d}__{m}__{'goc' if t == 'goc' else 'train' + t}"
loai_luot = lambda l: (l[0], l[1], l[3], "goc" if l[4] == "goc" else "nua")          # cac luot cung loai dai nhu nhau
epoch = lambda l: cd.EPOCH * (LAU if l[0] == "H2" else 1)


def tap(Z, l):
    """(chi so anh train - co the lap neu la train nguyen ban, chi so anh cham, chi so anh kiem dinh hoac None)."""
    p, b, r, _, t = l
    if p == "H1":
        tr = Z[f"{b}__goc_train_tep"] if t == "goc" else Z[f"{b}{r}__{t}"]; return tr.astype(np.int64), np.unique(Z[f"{b}__goc_test_tep"]).astype(np.int64), None
    v = Z[f"val__{r:02d}"].astype(np.int64); return np.setdiff1d(Z[f"{r:02d}__{t}"], v).astype(np.int64), Z[f"cham__{r:02d}"].astype(np.int64), v


def nhan(nd, Z, l):
    """(nhan cua moi anh, so lop). H1: chi cac lop co trong thu muc train cua bo do, danh so lai theo thu tu 24 lop. Anh ngoai cac lop do mang -1."""
    n24 = cd.nhan_lop(nd, 24)
    if l[0] == "H2":
        return n24, 24
    lop = np.unique(n24[Z[f"{l[1]}__goc_train_tep"]]); doi = np.full(24, -1); doi[lop] = np.arange(len(lop)); return doi[n24], len(lop)


def macro_can(y, p, w):
    """Macro-F1 (%) co trong so tren cac lop co trong y."""
    return float(100 * np.mean([2 * w[(y == k) & (p == k)].sum() / max(w[y == k].sum() + w[p == k].sum(), 1e-12) for k in np.unique(y)]))


def hoc(mang, K, kho, tr, y, hat, E, sau_epoch=None):
    """Chep tung buoc tu dg37_goi_cd.hoc, cach hoc moi (ban thu tren may kiem hai ham cho ket qua y het); so lop, so epoch va viec lam sau moi epoch la tham so. Tra ve (mang, lich su)."""
    import torch
    tb = kho.tb; amp = tb.type == "cuda"; m, dau, than = gg.dung_mang(mang, K, hat, tb); dem = torch.bincount(y, minlength=K).float(); B = cd.BATCH
    if (dem == 0).any() or len(dem) != K:
        raise RuntimeError("Có lớp không có ảnh train.")
    mat = torch.nn.CrossEntropyLoss(weight=len(y) / (K * dem)); tu = torch.optim.AdamW([{"params": dau, "lr": cd.LR_DAU}, {"params": than, "lr": cd.LR_THAN}], weight_decay=cd.WD); tl = torch.amp.GradScaler("cuda", enabled=amp)
    moi = math.ceil(len(y) / B); tong_buoc, nong = moi * E, cd.LAM_NONG * moi; lich = torch.optim.lr_scheduler.LambdaLR(tu, lambda b: (b + 1) / nong if b < nong else .5 * (1 + math.cos(math.pi * (b - nong) / max(tong_buoc - nong, 1))))
    g = torch.Generator(device=tb).manual_seed(hat * 7 + 1); ls = []; m.train()
    for ep in range(1, E + 1):
        t0 = time.time(); th = torch.randperm(len(y), generator=torch.Generator().manual_seed(hat * 1000 + ep)).to(tb); tong = torch.zeros((), device=tb)
        for a in range(0, len(y), B):
            i = th[a:a + B]
            if len(i) >= 2:                                                 # BatchNorm can it nhat 2 anh
                tu.zero_grad(set_to_none=True)
                with torch.autocast(tb.type, dtype=torch.float16, enabled=amp):
                    l = mat(m(kho.lay(tr[i], g)), y[i])
                tl.scale(l).backward(); tl.step(tu); tl.update(); tong += l.detach() * len(i)
            lich.step()
        ls.append({"epoch": ep, "train_loss": float(tong) / len(y), "giay": round(time.time() - t0, 2)})
        if not math.isfinite(ls[-1]["train_loss"]):
            raise RuntimeError(f"loss không hữu hạn ở epoch {ep}")
        if sau_epoch:                                                       # chi du doan, khong dung so ngau nhien nen khong doi viec hoc
            ls[-1].update(sau_epoch(ep, m)); m.train()
    return m, ls


def cau_hinh_luot(c, l):
    p, b, r, m, t = l; return {"giao_thuc": "goi_H", "phan": p, "bo": b, "lan": r, "mang": m, "train": t, **{x: c[x] for x in ("ma_goi", "ma_chia", "ma_chia_h", "ma_ke_hoach", "ma_nguon")}, "kieu": "toan_mang", "tang_cuong": True, "seed": (5000 if p == "H1" else 3000) + r, "epochs": epoch(l), "batch": cd.BATCH, "head_lr": cd.LR_DAU, "backbone_lr": cd.LR_THAN, "weight_decay": cd.WD, "trong_so": "IMAGENET1K_V1"}


def da_xong(c, l):
    d = c["RA"] / ten_luot(*l)
    if not ((d / "metrics.json").is_file() and (d / "du_doan.npz").is_file()):
        return False
    if json.loads((d / "metrics.json").read_text(encoding="utf-8"))["cau_hinh"] != cau_hinh_luot(c, l):
        raise ValueError(f"Lượt đã lưu khác cấu hình hoặc khác dữ liệu: {d}. Gỡ kết quả cũ khỏi Input rồi chạy lại.")
    return True


def mot_luot(c, l, kho, nd, Z):
    import torch
    t0 = time.time(); h = cau_hinh_luot(c, l); tb = kho.tb; d = c["RA"] / ten_luot(*l); d.mkdir(parents=True, exist_ok=True); tr_, te_, v_ = tap(Z, l); y_, K = nhan(nd, Z, l); assert y_[tr_].min() >= 0 and y_[te_].min() >= 0; tr, te = torch.tensor(tr_, device=tb), torch.tensor(te_, device=tb); y = torch.tensor(y_, device=tb)[tr]; luu = {"anh": te_.astype(np.int32)}
    if l[0] == "H1":
        assert l[4] == "goc" or len(np.unique(tr_)) == len(tr_); m, ls = hoc(l[3], K, kho, tr, y, h["seed"], h["epochs"]); p = cd.du_doan(m, kho, te); doan = p.argmax(1).astype(np.uint8); luu.update(doan=doan, p=p.astype(np.float16)); h_ = {}
    else:
        assert not np.intersect1d(tr_, np.r_[te_, v_]).size; cum = Z["cum"][v_]; _, i, n = np.unique(cum, return_inverse=True, return_counts=True); w = 1 / n[i]; va = torch.tensor(v_, device=tb); D = []

        def sau(ep, m):
            D.append(cd.du_doan(m, kho, te).argmax(1).astype(np.uint8)); return {"val_macro_f1": macro_can(y_[v_], cd.du_doan(m, kho, va).argmax(1), w)}
        m, ls = hoc(l[3], K, kho, tr, y, h["seed"], h["epochs"], sau); f = [x["val_macro_f1"] for x in ls]; tot = int(np.argmax(f)); doan = D[tot]; luu.update(doan=doan, doan_epoch=np.stack(D), val=np.array(f)); h_ = {"epoch_tot_nhat": tot + 1, "so_anh_val": len(v_)}; p = np.zeros(1)
    if not np.isfinite(p).all():
        raise RuntimeError(f"{d.name}: dự đoán có giá trị không hữu hạn.")
    dung = float((doan == y_[te_]).mean()); np.savez_compressed(d / "du_doan.npz", **luu)
    hl.ghi_json(d / "metrics.json", {"cau_hinh": h, "so_lop": K, "so_anh_train": len(tr), "so_anh_cham": len(te), **h_, "lich_su": ls, "ti_le_dung": round(dung, 5), "giay_ca_luot": round(time.time() - t0, 1), "torch": str(torch.__version__), "thiet_bi": torch.cuda.get_device_name() if tb.type == "cuda" else "CPU"})
    print(f"XONG {d.name} | {(time.time() - t0) / 60:.1f} phút | loss cuối {ls[-1]['train_loss']:.4f} | đúng {100 * dung:.1f}%" + (f" | epoch tốt nhất {h_['epoch_tot_nhat']}" if h_ else ""), flush=True)


def _mo(c):
    import torch
    tb = hl.thiet_bi(); torch.backends.cudnn.benchmark = tb.type == "cuda"; return pd.read_csv(c["TAM"] / "muc_luc.csv", dtype=str), dict(np.load(c["chia"])), cd.Kho(c, tb)


def buoc_do(c):
    """Chay that vai chuc buoc cua moi mang bang dung ham hoc: loi thi lo ngay, va uoc tinh gio."""
    import torch
    nd, Z, kho = _mo(c); toc, tb = {}, kho.tb; n = (100 if tb.type == "cuda" else 2) * cd.BATCH; rng = np.random.default_rng(0)
    for m in MANG:
        l = ("H1", "B", 0, m, "1"); tr_ = tap(Z, l)[0]; y_, K = nhan(nd, Z, l); dau = np.array([tr_[y_[tr_] == k][0] for k in range(K)]); tr_ = np.r_[dau, rng.choice(tr_, max(n - K, 0))]; tr = torch.tensor(tr_, device=tb); _, ls = hoc(m, K, kho, tr, torch.tensor(y_, device=tb)[tr], 0, 2); toc[m] = len(tr_) / max(ls[1]["giay"], 1e-3)      # epoch dau de lam nong, chi tinh gio epoch hai
    giay = {}
    for l in ds_luot(1, 1):
        tr, te, v = tap(Z, l); giay["|".join(loai_luot(l))] = epoch(l) * (len(tr) + (0 if v is None else .4 * (len(te) + len(v)))) / toc[l[3]] + 25
    hl.ghi_json(c["TAM"] / "uoc_tinh.json", {"toc_do": toc, "giay_moi_luot": giay}); print("Tốc độ đo được (ảnh/giây):", {k: round(v) for k, v in toc.items()}); print("Ước tính mỗi lượt (phút):", {k: round(v / 60, 1) for k, v in giay.items()}, flush=True)


def buoc_chay(c):
    nd, Z, kho = _mo(c); khoa = c["TAM"] / "khoa"; khoa.mkdir(exist_ok=True); u = json.loads((c["TAM"] / "uoc_tinh.json").read_text(encoding="utf-8"))["giay_moi_luot"]
    for l in ds_luot(c["so_doi"], c["so_cap"]):
        if da_xong(c, l):
            continue
        if time.time() + 1.15 * u["|".join(loai_luot(l))] > c["han"]:
            print(f"Sắp hết giờ của phiên, không mở lượt {ten_luot(*l)}.", flush=True); return
        try:
            os.close(os.open(khoa / ten_luot(*l), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        mot_luot(c, l, kho, nd, Z)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("buoc", choices=["anh", "do", "chay"]); a.add_argument("--cau_hinh", required=True); a = a.parse_args(); c = hl.doc_cau_hinh(a.cau_hinh); hl.lap_muc_luc = cd.lap_muc_luc
    {"anh": lambda: hl.buoc_anh(c), "do": lambda: buoc_do(c), "chay": lambda: buoc_chay(c)}[a.buoc]()
