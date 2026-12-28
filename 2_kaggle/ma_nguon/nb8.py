# %% [markdown]
# DG37 · Notebook 8 (Gói F): kiểm ảnh trùng bằng SSCD

Máy dùng SSCD, một công cụ dò bản sao có sẵn, để kiểm lại các liên kết ảnh trùng của bài. **Không huấn luyện mô hình nào.** Ước chừng 30 đến 60 phút.

**Cài đặt bên phải:** Accelerator **GPU T4 x2**, Internet **On** (để tải SSCD, 99 MB).

**Gắn vào (Add Input), đủ bốn mục như notebook 7:**
1. `dg37-goi1`, hoặc notebook `dg37-3-du-lieu-goi1` (mục *Your Work*)
2. `sriramr/fruits-fresh-and-rotten-for-classification`
3. `swoyam2609/fresh-and-stale-classification`
4. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`

Bấm **Save Version → Save & Run All (Commit)**. Khi xong, dòng cuối in `XONG NOTEBOOK 8`. Vào thẻ **Output**, tải `dg37_goi_F.zip`.

Kết quả gồm mã số cặp ảnh, độ giống nhau, và 96 ảnh nhỏ để làm hình minh họa (chỉ lấy từ hai bộ có giấy phép mở). Kế hoạch tính đã khóa trước khi chạy: `1_du_lieu/KE_HOACH_GOI_F.md`. Để notebook ở chế độ riêng tư.
# %%
MA_KE_HOACH = "@@KE_HOACH@@"   # mã của bản kế hoạch đã khóa trước khi chạy, đừng sửa
MA_GOI = "bd1ea6036a60c50c"    # mã gói dữ liệu của notebook 3
# %% tep dg37_do_trung.py
# %% tep dg37_goi_F.py
# %% tep goi_f.b64
# %%
import base64, hashlib, json, os, shutil, subprocess, sys, time, urllib.request
from pathlib import Path

T0 = time.time()
VAO, LAM = Path(os.environ.get("DG37_VAO", "/kaggle/input")), Path(os.environ.get("DG37_RA", "/kaggle/working"))
BO = {"sriramr": "sriramr/fruits-fresh-and-rotten-for-classification", "swoyam2609": "swoyam2609/fresh-and-stale-classification", "muhriddin": "muhriddinmuxiddinov/fruits-and-vegetables-dataset"}
SLUG = {v.split("/")[1] for v in BO.values()}


def tim(ten, la_tep, sau=8):
    """Mọi thư mục (hoặc tệp) mang tên này trong phần Input, không lục vào bên trong các bộ ảnh."""
    ra = []
    for d, con, tep in os.walk(VAO):
        if ten in (tep if la_tep else con):
            ra.append(Path(d) / ten)
        con[:] = [] if len(Path(d).relative_to(VAO).parts) >= sau else [x for x in con if x not in SLUG]
    return ra


thieu, GOC = [], {}
for b, dd in BO.items():
    p = tim(dd.split("/")[1], False)
    if p:
        GOC[b] = str(p[0])
    else:
        thieu.append(dd)
f = [p.parent for p in tim("tom_tat_goi1.json", True) if (p.parent / "chia.npz").is_file()]
if not f:
    thieu.append("dg37-goi1 hoặc notebook dg37-3-du-lieu-goi1 (mục Your Work)")
if thieu:                       # báo một lần cho đủ, khỏi chạy đi chạy lại
    raise FileNotFoundError("CHƯA GẮN: " + "; ".join(thieu) + ". Bấm Add Input, thêm đủ rồi chạy lại.")
DU_LIEU = f[0]
goi = json.loads((DU_LIEU / "tom_tat_goi1.json").read_text(encoding="utf-8"))["ma_goi"]
if goi != os.environ.get("DG37_MA_GOI", MA_GOI):
    raise ValueError(f"dg37-goi1 đang gắn có mã {goi}, cần {MA_GOI}. Gắn đúng bộ đã dùng cho notebook 7.")
try:
    SO_GPU = sum(x.startswith("GPU ") for x in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
except FileNotFoundError:
    SO_GPU = 0
if not SO_GPU and not os.environ.get("DG37_CHO_CPU"):
    raise RuntimeError("Chưa bật GPU. Vào Settings → Accelerator → GPU T4 x2 rồi chạy lại.")
TAM = Path(os.environ.get("DG37_TAM") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_goi_F"
shutil.rmtree(TAM, ignore_errors=True)
TAM.mkdir(parents=True)
KQ = LAM / "dg37_goi_F"
KQ.mkdir(parents=True, exist_ok=True)
v = json.loads(Path("goi_f.b64").read_text(encoding="utf-8"))
raw = base64.b64decode(v["du_lieu"])
import pandas as pd
sha = pd.read_csv(DU_LIEU / "anh.csv", dtype=str).sha256
if hashlib.sha256(raw).hexdigest() != v["sha256"] or hashlib.sha256("".join(sha).encode()).hexdigest() != v["ma_danh_sach_anh"]:
    raise ValueError("Danh sách ảnh không khớp. Import lại notebook 8 và gắn đúng dg37-goi1.")
(TAM / "goi_f.npz").write_bytes(raw)
con = shutil.disk_usage(TAM).free / 2**30
print("Mã gói:", goi, "| mã danh sách:", v["ma_goi_f"], "| mã kế hoạch:", MA_KE_HOACH, "| số GPU:", SO_GPU, f"| đĩa tạm còn {con:.0f} GB")
if con < float(os.environ.get("DG37_DIA", 17)):
    raise RuntimeError(f"Đĩa tạm chỉ còn {con:.0f} GB, cần 17 GB. Bấm Run → Restart & clear, rồi chạy lại.")
# %% [markdown]
## Bước 1. Tải SSCD
# %%
DIA_CHI = "https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt"      # bản chính thức của tác giả
CO = 98791638
if os.environ.get("DG37_SSCD"):
    shutil.copy(os.environ["DG37_SSCD"], TAM / "sscd.pt")
else:
    for lan in range(4):
        try:
            urllib.request.urlretrieve(DIA_CHI, TAM / "sscd.pt")
            if (TAM / "sscd.pt").stat().st_size == CO:
                break
            loi = f"tệp tải về {(TAM / 'sscd.pt').stat().st_size} byte, cần {CO}"
        except Exception as e:
            loi = str(e)
        print("Chưa tải được, thử lại:", loi, flush=True)
        time.sleep(10)
    else:
        raise RuntimeError(f"Không tải được SSCD ({loi}). Bật Internet ở phần Settings rồi chạy lại.")
MA_SSCD = hashlib.sha256((TAM / "sscd.pt").read_bytes()).hexdigest()
print("Đã có SSCD, mã", MA_SSCD[:16])
import torch
tb = "cuda" if torch.cuda.is_available() else "cpu"
m = torch.jit.load(str(TAM / "sscd.pt"), map_location=tb).eval()      # thử ngay, hỏng thì biết sớm
with torch.inference_mode():
    e = m(torch.rand(2, 3, 320, 320, device=tb)).float().cpu()
if e.shape != (2, 512) or not torch.allclose(e.norm(dim=1), torch.ones(2), atol=.02):
    raise RuntimeError(f"SSCD cho kết quả lạ: {tuple(e.shape)}. Chụp lại để kiểm tra.")
del m
torch.cuda.empty_cache()
print("SSCD chạy được trên", tb, "| torch", torch.__version__)
Path("cau_hinh_goi_F.json").write_text(json.dumps({"du_lieu": str(DU_LIEU), "goc_bo": GOC, "tam": str(TAM), "ra": str(KQ), "goi_f": str(TAM / "goi_f.npz")}, ensure_ascii=False), encoding="utf-8")


def chay(*viec):
    """Chạy các lệnh cùng lúc, mỗi lệnh một GPU, in nhật ký ngay khi có."""
    P = []
    for g, x in enumerate(viec):
        nk = open(TAM / f"nhat_ky_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **({"CUDA_VISIBLE_DEVICES": str(g)} if SO_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_goi_F.py", *x, "--cau_hinh", "cau_hinh_goi_F.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
    while True:
        song = [p.poll() is None for p, _ in P]
        for g, (_, doc) in enumerate(P):
            for dong in doc.read().splitlines():
                print(f"[{g}] {dong}" if len(P) > 1 else dong, flush=True)
        if not any(song):
            break
        time.sleep(1)
    if any(p.returncode for p, _ in P):
        raise RuntimeError("Có bước bị lỗi, xem nhật ký ngay phía trên. Chụp lại để kiểm tra.")
    print(f"— {(time.time() - T0) / 60:.1f} phút kể từ đầu phiên")
# %% [markdown]
## Bước 2. Đọc ảnh
# %%
chay(["anh"])
# %% [markdown]
## Bước 3. Tính véc tơ SSCD, mỗi ảnh 24 hướng
# %%
n = max(SO_GPU, int(os.environ.get("DG37_TIEN_TRINH", 1)))
chay(*[["nhung", "--gpu", str(g), "--so_gpu", str(n)] for g in range(n)])
(TAM / "rgb.npy").unlink()
# %% [markdown]
## Bước 4. So mọi cặp ảnh
# %%
chay(["so", "--so_gpu", str(n)])
# %% [markdown]
## Bước 5. Xuất ảnh minh họa
# %%
chay(["mau"])
# %% [markdown]
## Bước 6. Đóng gói
# %%
sys.path.insert(0, os.getcwd())
import dg37_goi_F as gf

tt = {"ma_ke_hoach": MA_KE_HOACH, "ma_goi": goi, "ma_goi_f": v["ma_goi_f"], "ma_nguon": gf.ma_tep("dg37_goi_F.py"), "ma_nguon_goi_e": gf.ma_tep("dg37_do_trung.py"), "sscd": DIA_CHI.split("/")[-1], "sha256_sscd": MA_SSCD, "canh": gf.CANH, "so_huong": len(gf.HUONG), "so_gpu": SO_GPU, "phut": round((time.time() - T0) / 60, 1)}
(KQ / "tom_tat_goi_F.json").write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")
shutil.make_archive(str(LAM / "dg37_goi_F"), "zip", KQ)
shutil.rmtree(TAM, ignore_errors=True)
z = LAM / "dg37_goi_F.zip"
print(f"XONG NOTEBOOK 8 sau {(time.time() - T0) / 60:.0f} phút. Vào thẻ Output, tải dg37_goi_F.zip ({z.stat().st_size / 1e6:.0f} MB).")
