# DG37, goi G - 100 luot huan luyen them. Ke hoach da khoa: 1_du_lieu/KE_HOACH_GOI_G.md
#   G1  mo hinh THUONG tren cach chia cua thi nghiem 1: hoc moi anh ngoai phan test, 5 cau hinh cu, cach hoc cu        50 luot
#   G2  mo hinh THUONG tren cach chia cua thi nghiem 3: ResNet18, 24 lop, cach hoc moi                                 10 luot
#   G3  MobileNetV2, 24 lop, cach hoc moi, hai tap train cua thi nghiem 3                                              20 luot
#   G4  ResNet18, 24 lop, cach hoc moi, hai tap train cua thi nghiem 3, HAT GIONG KHAC                                 20 luot
# Dung lai nguyen ham cua goi 1 (G1) va cua goi C+D (G2-G4). Chi them: MobileNetV2, va luu du doan o vai epoch giua chung.
import argparse, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd

import dg37_goi1_huan_luyen as g1
import dg37_goi_cd as cd
import dg37_huan_luyen as hl

CH1 = (("ResNet18", "toan_mang"), ("DINOv2", "finetune"), ("ResNet18", "finetune"), ("DINOv2", "frozen"), ("ResNet18", "frozen"))
cd.CAU_HINH["mbv2_24_tc"] = ("MobileNetV2", 24, True)
SO_CAP, EPOCH_LUU = 10, (1, 2, 3, 5, 8, 11, 15)


def ds_luot(so_cap):
    """(phan, cap chia, cau hinh, tap train). Phan truoc xong het mo sang phan sau."""
    K = range(so_cap); return [("G1", k, "__".join(c), "thuong") for c in CH1 for k in K] + [("G2", k, "r18_24_tc", "thuong") for k in K] + [("G3", k, "mbv2_24_tc", b) for k in K for b in (1, 2)] + [("G4", k, "r18_24_tc", b) for k in K for b in (1, 2)]


ten_luot = lambda p, k, c, b: f"{p}__{k:02d}__{c}__{'thuong' if b == 'thuong' else f'train{b}'}"
kho_cua = lambda l: l[2].split("__")[0] if l[0] == "G1" and not l[2].endswith("toan_mang") else "anh"          # "DINOv2" / "ResNet18": dac trung luu san; "anh": doc thang anh


def tap(c, l):
    """(vi tri anh train, vi tri anh test) cua mot luot."""
    p, k, _, b = l; Z = np.load(c["DL"] / "chia.npz") if p == "G1" else np.load(c["chia"]); te = Z[f"test__{k:02d}" if p == "G1" else f"{k:02d}__test"].astype(np.int64)
    tr = np.setdiff1d(np.arange(c["so_anh"]), te) if b == "thuong" else Z[f"{k:02d}__{b}"].astype(np.int64); assert not np.intersect1d(tr, te).size; return tr, te


def dung_mang(mang, so_lop, hat, tb):
    if mang != "MobileNetV2":
        return cd.dung_mang(mang, so_lop, hat, tb)
    import torch
    import torchvision.models as tv
    random.seed(hat); torch.manual_seed(hat); m = tv.mobilenet_v2(weights=None if os.environ.get("DG37_TRONG_SO_GIA") else tv.MobileNet_V2_Weights.IMAGENET1K_V1); torch.manual_seed(hat)
    m.classifier[1] = dau = torch.nn.Linear(m.classifier[1].in_features, so_lop); m = m.to(tb, memory_format=torch.channels_last); d = {id(p) for p in dau.parameters()}; return m, [p for p in m.parameters() if id(p) in d], [p for p in m.parameters() if id(p) not in d]


def hoc(ch, kho, tr, y, hat, te):
    """Chep tung buoc tu dg37_goi_cd.hoc (ban thu tren may kiem hai ham cho ket qua y het), them du doan tren phan test o cac epoch EPOCH_LUU. Tra ve (mang, lich su, {epoch: lop du doan})."""
    import torch
    mang, K, tc = cd.CAU_HINH[ch]; tb = kho.tb; amp = tb.type == "cuda"; m, dau, than = dung_mang(mang, K, hat, tb); dem = torch.bincount(y, minlength=K).float(); E, B = cd.EPOCH, cd.BATCH
    if (dem == 0).any():
        raise RuntimeError("Có lớp không có ảnh train.")
    mat = torch.nn.CrossEntropyLoss(weight=len(y) / (K * dem)); tu = torch.optim.AdamW([{"params": dau, "lr": cd.LR_DAU}, {"params": than, "lr": cd.LR_THAN}], weight_decay=cd.WD); tl = torch.amp.GradScaler("cuda", enabled=amp)
    moi, tong_buoc = math.ceil(len(y) / B), math.ceil(len(y) / B) * E; nong = cd.LAM_NONG * moi; he = (lambda b: (b + 1) / nong if b < nong else .5 * (1 + math.cos(math.pi * (b - nong) / max(tong_buoc - nong, 1)))) if tc else (lambda b: 1.0); lich = torch.optim.lr_scheduler.LambdaLR(tu, he)
    g = torch.Generator(device=tb).manual_seed(hat * 7 + 1) if tc else None; ls, giua = [], {}; m.train()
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
        if ep in EPOCH_LUU and ep < E:                                      # du_doan khong dung so ngau nhien nen khong doi viec hoc
            giua[ep] = cd.du_doan(m, kho, te).argmax(1).astype(np.uint8); m.train()
    return m, ls, giua


def cau_hinh_luot(c, l):
    p, k, ch, b = l; chung = {"giao_thuc": "goi_G", "phan": p, "cap": k, "train": b, "cau_hinh": ch, **{x: c[x] for x in ("ma_goi", "ma_chia", "ma_ke_hoach", "ma_nguon")}, "head_lr": cd.LR_DAU, "backbone_lr": cd.LR_THAN, "weight_decay": cd.WD, "trong_so": "IMAGENET1K_V1", "chon_epoch_theo": "epoch cuoi"}
    if p == "G1":
        return {**chung, "mang": ch.split("__")[0], "kieu": ch.split("__")[1], "so_lop": 2, "tang_cuong": False, "seed": 1000 + k, "epochs": g1.EPOCH, "batch": g1.BATCH, "dino_ref": hl.DINO_REF}
    mang, K, tc = cd.CAU_HINH[ch]; return {**chung, "mang": mang, "kieu": "toan_mang", "so_lop": K, "tang_cuong": tc, "seed": (4000 if p == "G4" else 3000) + k, "epochs": cd.EPOCH, "batch": cd.BATCH, "epoch_luu": list(EPOCH_LUU)}


def da_xong(c, l):
    d = c["RA"] / ten_luot(*l)
    if not ((d / "metrics.json").is_file() and (d / "du_doan.npz").is_file()):
        return False
    if json.loads((d / "metrics.json").read_text(encoding="utf-8"))["cau_hinh"] != cau_hinh_luot(c, l):
        raise ValueError(f"Lượt đã lưu khác cấu hình hoặc khác dữ liệu: {d}. Gỡ kết quả cũ khỏi Input rồi chạy lại.")
    return True


class KhoDiem(g1.KhoDiem):
    """Kho anh cua goi 1, dung chung vung nho GPU voi kho cua goi C+D."""

    def __init__(s, k):
        s.ten, s.x, s.tb, s.tbinh, s.dlech = "diem", k.x, k.tb, k.tbinh, k.dlech


def mo_kho(c, ten, tb):
    import torch
    if tb.type == "cuda":
        torch.cuda.empty_cache(); torch.backends.cudnn.benchmark = True
    return (hl.tao_mang("ResNet18"), cd.Kho(c, tb)) if ten == "anh" else (hl.tao_mang(ten), hl.KhoAnh(c, ten, tb))


def mot_luot(c, l, goc, kho, nd):
    import torch
    p, k, ch, b = l; t0 = time.time(); h = cau_hinh_luot(c, l); tb = kho.tb; d = c["RA"] / ten_luot(*l); d.mkdir(parents=True, exist_ok=True); tr_, te_ = tap(c, l); tr, te = torch.tensor(tr_, device=tb), torch.tensor(te_, device=tb); that = cd.nhan_lop(nd, h["so_lop"]); y = torch.tensor(that, device=tb)[tr]
    if p == "G1":
        kieu = h["kieu"]; kh = KhoDiem(kho) if kieu == "toan_mang" else kho; mo, dau, than = g1.dung_mo_hinh(goc, kieu, h["seed"], tb); ls = g1.hoc(mo, dau, than, kh, kieu, tr, y, h["seed"]); x = hl.du_doan(mo, kh, kieu, te); doan = (x > .5).astype(np.uint8); luu = {"doan": doan, "p": x.astype(np.float32)}
    else:
        mo, ls, giua = hoc(ch, kho, tr, y, h["seed"], te); x = cd.du_doan(mo, kho, te); doan = x.argmax(1).astype(np.uint8); luu = {"doan": doan, "p": x.astype(np.float16), **{f"doan_ep{e:02d}": v for e, v in giua.items()}}
    if not np.isfinite(x).all():
        raise RuntimeError(f"{d.name}: dự đoán có giá trị không hữu hạn.")
    dung = float((doan == that[te_]).mean()); np.savez_compressed(d / "du_doan.npz", **luu)
    hl.ghi_json(d / "metrics.json", {"cau_hinh": h, "so_anh_train": len(tr), "so_anh_test": len(te), "lich_su": ls, "ti_le_dung_test": round(dung, 5), "giay_ca_luot": round(time.time() - t0, 1), "torch": str(torch.__version__), "thiet_bi": torch.cuda.get_device_name() if tb.type == "cuda" else "CPU"})
    print(f"XONG {d.name} | {(time.time() - t0) / 60:.1f} phút | loss cuối {ls[-1]['train_loss']:.4f} | đúng {100 * dung:.1f}% ảnh test", flush=True)


def _nd(c):
    nd = pd.read_csv(c["TAM"] / "muc_luc.csv", dtype=str); c["so_anh"] = len(nd); return nd


def buoc_do(c):
    """Chay vai chuc buoc cua moi cau hinh: loi thi lo ngay, va uoc tinh gio. Dung ham do toc do co san cua goi 1 va goi C+D."""
    import torch
    tb = hl.thiet_bi(); nd = _nd(c); toc, n = {}, {}; cu, cd.dung_mang = cd.dung_mang, dung_mang_do
    for ten in ("DINOv2", "ResNet18", "anh"):
        goc = kho = None; goc, kho = mo_kho(c, ten, tb)
        for l in {x[2]: x for x in ds_luot(1) if kho_cua(x) == ten}.values():
            tr = torch.tensor(tap(c, l)[0], device=tb); h = cau_hinh_luot(c, l); y = torch.tensor(cd.nhan_lop(nd, h["so_lop"]), device=tb)[tr]; b = 100 if tb.type == "cuda" else 2; n[l[2]] = len(tr)
            toc[l[2]] = g1.hoc(*g1.dung_mo_hinh(goc, h["kieu"], 0, tb), KhoDiem(kho) if ten == "anh" else kho, h["kieu"], tr, y, 0, b) if l[0] == "G1" else cd.hoc(l[2], kho, tr, y, 0, b)
    cd.dung_mang = cu; giay = {t: n[t] * cd.EPOCH / v + 40 for t, v in toc.items()}; hl.ghi_json(c["TAM"] / "uoc_tinh.json", {"toc_do": toc, "giay_moi_luot": giay})
    print("Tốc độ đo được (ảnh/giây):", {t: round(v) for t, v in toc.items()}); print("Ước tính mỗi lượt (phút):", {t: round(v / 60, 1) for t, v in giay.items()}, flush=True)


_goc_dung_mang = cd.dung_mang


def dung_mang_do(mang, so_lop, hat, tb):
    """Cho cd.hoc (chi dung khi do toc do) biet MobileNetV2, khong goi vong."""
    if mang != "MobileNetV2":
        return _goc_dung_mang(mang, so_lop, hat, tb)
    return dung_mang(mang, so_lop, hat, tb)


def buoc_chay(c, gpu):
    tb = hl.thiet_bi(); nd = _nd(c); khoa = c["TAM"] / "khoa"; khoa.mkdir(exist_ok=True); u = json.loads((c["TAM"] / "uoc_tinh.json").read_text(encoding="utf-8"))["giay_moi_luot"]; dang = goc = kho = None
    for ten in (("anh", "DINOv2", "ResNet18") if gpu % 2 == 0 else ("DINOv2", "ResNet18", "anh")):      # GPU 0 lam cac mang hoc toan bo truoc, GPU 1 lam phan nhe roi sang giup
        for l in [x for x in ds_luot(c["so_cap"]) if kho_cua(x) == ten]:
            if da_xong(c, l):
                continue
            if time.time() + 1.15 * u[l[2]] > c["han"]:
                print(f"Sắp hết giờ của phiên, không mở lượt {ten_luot(*l)}.", flush=True); return
            try:
                os.close(os.open(khoa / ten_luot(*l), os.O_CREAT | os.O_EXCL))
            except FileExistsError:
                continue
            if dang != ten:
                goc = kho = None; goc, kho = mo_kho(c, ten, tb); dang = ten
            mot_luot(c, l, goc, kho, nd)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("buoc", choices=["anh", "mang", "do", "chay"]); a.add_argument("--cau_hinh", required=True); a.add_argument("--mang", choices=hl.MANG); a.add_argument("--gpu", type=int, default=0); a = a.parse_args(); c = hl.doc_cau_hinh(a.cau_hinh); hl.lap_muc_luc = cd.lap_muc_luc
    {"anh": lambda: hl.buoc_anh(c), "mang": lambda: hl.buoc_mang(c, a.mang), "do": lambda: buoc_do(c), "chay": lambda: buoc_chay(c, a.gpu)}[a.buoc]()
