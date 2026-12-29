# DG37, goi V - vision transformer (DeiT-S/16) hoc toan mang, 24 lop, cach hoc moi, hai tap train cua thi nghiem thu hai. Ke hoach da khoa: 1_du_lieu/KE_HOACH_GOI_V.md
# Dung lai NGUYEN ham hoc, tang cuong, du doan cua dg37_goi_cd.py; chi thay mang. Chay het cach chia nay moi sang cach chia sau, dung theo dong ho.
import argparse, json, os, random, sys, time

import numpy as np

import dg37_goi_cd as cd
import dg37_huan_luyen as hl

CH, URL = "vit_24_tc", "https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth"          # tam ky tu cuoi ten tep la dau sha256, torch tu kiem
cd.CAU_HINH.clear(); cd.CAU_HINH[CH] = ("DeiT-S/16", 24, True); SO_CAP = 10


def ds_luot(so_cap):
    return [(k, CH, b) for k in range(so_cap) for b in cd.BEN]


ten_luot = cd.ten_luot


def dung_mang(mang, so_lop, hat, tb):
    import timm, torch
    random.seed(hat); torch.manual_seed(hat); gia = bool(os.environ.get("DG37_TRONG_SO_GIA")); m = timm.create_model("deit_small_patch16_224", pretrained=False)
    if not gia:
        try:
            m.load_state_dict(torch.hub.load_state_dict_from_url(URL, map_location="cpu", check_hash=True, weights_only=True)["model"])
        except Exception as e:                                              # cung bo trong so, lay tu Hugging Face
            print("Tải trọng số từ nguồn thứ nhất không được, thử nguồn thứ hai:", repr(e)[:200], flush=True); m = timm.create_model("deit_small_patch16_224.fb_in1k", pretrained=True)
    torch.manual_seed(hat); m.head = dau = torch.nn.Linear(m.head.in_features, so_lop); m = m.to(tb, memory_format=torch.channels_last); d = {id(p) for p in dau.parameters()}; return m, [p for p in m.parameters() if id(p) in d], [p for p in m.parameters() if id(p) not in d]


_cau_hinh_cd = cd.cau_hinh_luot


def cau_hinh_luot(c, k, ch, b):
    return {**_cau_hinh_cd(c, k, ch, b), "giao_thuc": "goi_V", "ma_nguon_cd": c["ma_nguon_cd"], "kieu": "toan_mang", "trong_so": "deit_small_patch16_224-cd65a155"}


cd.dung_mang, cd.cau_hinh_luot = dung_mang, cau_hinh_luot                   # cd.hoc, cd.mot_luot va cd.da_xong goi hai ham nay


def can(c, k, b, giay, so_gpu, bay_gio, da_do=False):
    """Co duoc mo luot nay khong. Tap train 1 mo truoc nen phai du gio cho ca hai luot cua cach chia; tap train 2 la luot di sau nen duoc noi tay hon mot chut. da_do: giay la so do cua mot luot that, khong phai uoc tinh tu vai chuc buoc."""
    he = (1.06 if da_do else 1.10) if b == 1 else 1.03; return bay_gio + he * giay * (2 if b == 1 and so_gpu < 2 and not cd.da_xong(c, k, CH, 2) else 1) <= c["han"]


def buoc_chay(c, gpu):
    tb, nd, Z, kho = cd._mo(c); khoa = c["TAM"] / "khoa"; khoa.mkdir(exist_ok=True); giay = json.loads((c["TAM"] / "uoc_tinh.json").read_text(encoding="utf-8"))["giay_moi_luot"][CH]; da_do = False
    for k, ch, b in ds_luot(c["so_cap"]):
        if cd.da_xong(c, k, ch, b):
            continue
        if (khoa / ten_luot(k, ch, b)).exists():                            # GPU kia dang lam
            continue
        if b == 1 and not can(c, k, b, giay, c["so_gpu"], time.time(), da_do):
            print(f"Sắp hết giờ, không mở cách chia {k}.", flush=True); return
        if b == 2 and not (cd.da_xong(c, k, ch, 1) or (khoa / ten_luot(k, ch, 1)).exists()):
            print(f"Tập train 1 của cách chia {k} không được mở, dừng ở đây.", flush=True); return
        if b == 2 and not can(c, k, b, giay, c["so_gpu"], time.time(), da_do):
            print(f"Sắp hết giờ, không mở tập train 2 của cách chia {k}.", flush=True); return
        try:
            os.close(os.open(khoa / ten_luot(k, ch, b), os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        t0 = time.time(); cd.mot_luot(c, kho, nd, Z, k, ch, b); giay, da_do = time.time() - t0, True          # tu luot thu hai tro di dung so do that
        print(f"    còn {(c['han'] - time.time()) / 60:.0f} phút trước giờ dừng", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    a = argparse.ArgumentParser(); a.add_argument("buoc", choices=["anh", "do", "chay"]); a.add_argument("--cau_hinh", required=True); a.add_argument("--gpu", type=int, default=0); a = a.parse_args(); c = hl.doc_cau_hinh(a.cau_hinh); hl.lap_muc_luc = cd.lap_muc_luc
    {"anh": lambda: hl.buoc_anh(c), "do": lambda: cd.buoc_do(c, a.gpu), "chay": lambda: buoc_chay(c, a.gpu)}[a.buoc]()
