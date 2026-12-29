# %% [markdown]
# DG37 · Notebook 12 (Gói V): một vision transformer trên bài toán 24 lớp

DeiT-S/16 (ViT-S/16) học toàn mạng, 24 lớp, trên đúng các tập train của thí nghiệm thứ hai. Mỗi cách chia hai lượt. **Notebook tự dừng trước khi hết giờ GPU**, chạy được bao nhiêu cách chia thì lấy bấy nhiêu.

**Trước khi chạy:** xem số giờ GPU còn lại rồi sửa số `GIO_CON_LAI` ở ô ngay dưới.

**Cài đặt bên phải:** Accelerator **GPU T4 x2**, Internet **On**.

**Gắn vào (Add Input), đủ bốn mục như notebook 7, 9 và 10:**
1. `dg37-goi1`, hoặc notebook `dg37-3-du-lieu-goi1` (mục *Your Work*)
2. `sriramr/fruits-fresh-and-rotten-for-classification`
3. `swoyam2609/fresh-and-stale-classification`
4. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`
5. Chỉ khi lần trước bị đứt giữa chừng: kết quả của chính notebook 12 này

Bấm **Save Version → Save & Run All (Commit)**. Dòng cuối in `XONG NOTEBOOK 12` là được, kể cả khi chưa đủ mười cách chia.

Kế hoạch tính đã khóa trước khi chạy, nguyên văn nằm trong ô ngay dưới mã kế hoạch.
# %%
GIO_CON_LAI = 2.0              # SỬA SỐ NÀY: số giờ GPU còn lại Kaggle đang ghi, ví dụ còn 1 giờ 50 phút thì ghi 1.8 (ghi thấp hơn một chút cho chắc)

MA_KE_HOACH = "@@KE_HOACH@@"   # mã của bản kế hoạch đã khóa trước khi chạy, đừng sửa
MA_GOI = "bd1ea6036a60c50c"    # mã gói dữ liệu của notebook 3
CHUA_LAI = 0.15                # chừa 9 phút để mở máy và đóng gói; hết giờ giữa chừng thì Kaggle tắt máy và mất kết quả
# %% tep KE_HOACH_GOI_V.md
# %% tep dg37_huan_luyen.py
# %% tep dg37_goi1_phan_tich.py
# %% tep dg37_goi_cd.py
# %% tep dg37_goi_V.py
# %% tep chia_cd.b64
# %%
import base64, hashlib, json, lzma, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
CHE_DO = os.environ.get("DG37_CHE_DO", "day_du")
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
f = [p.parent for p in tim("tom_tat_goi1.json", True) if (p.parent / "anh.csv").is_file()]
if not f:
    thieu.append("dg37-goi1 hoặc notebook dg37-3-du-lieu-goi1 (mục Your Work)")
if thieu:                       # báo một lần cho đủ, khỏi chạy đi chạy lại
    raise FileNotFoundError("CHƯA GẮN: " + "; ".join(thieu) + ". Bấm Add Input, thêm đủ rồi chạy lại.")
DU_LIEU = f[0]
goi = json.loads((DU_LIEU / "tom_tat_goi1.json").read_text(encoding="utf-8"))["ma_goi"]
if goi != os.environ.get("DG37_MA_GOI", MA_GOI):
    raise ValueError(f"dg37-goi1 đang gắn có mã {goi}, cần {MA_GOI}. Gắn đúng bộ đã dùng cho notebook 4.")
try:
    SO_GPU = sum(x.startswith("GPU ") for x in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
except FileNotFoundError:
    SO_GPU = 0
if not SO_GPU and not os.environ.get("DG37_CHO_CPU"):
    raise RuntimeError("Chưa bật GPU. Vào Settings → Accelerator → GPU T4 x2 rồi chạy lại.")
TAM = Path(os.environ.get("DG37_TAM") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_goi_V"
TAM.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(TAM).free < 8 * 2**30 and CHE_DO == "day_du":
    raise OSError("Cần khoảng 8 GB đĩa tạm.")

# cách chia mang sẵn trong notebook, kiểm lại bằng mã băm
import numpy as np
sys.path.insert(0, os.getcwd())
try:
    import timm
except ImportError:             # Kaggle thường có sẵn
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "timm"], check=True)
import dg37_goi_V as gv
cd = gv.cd
assert hashlib.sha256((Path("KE_HOACH_GOI_V.md").read_text(encoding="utf-8").rstrip() + "\n").encode()).hexdigest()[:16] == MA_KE_HOACH, "Bản kế hoạch trong notebook khác bản đã khóa."
v = json.loads(Path("chia_cd.b64").read_text(encoding="utf-8"))
raw = base64.b64decode(v["du_lieu"])
assert hashlib.sha256(raw).hexdigest() == v["sha256"], "Phần cách chia bị hỏng, tải lại notebook từ đầu."
S = np.frombuffer(lzma.decompress(raw), np.uint8).reshape(10, -1)      # 1 train 1, 2 train 2, 3 cả hai, 4 test, 0 không dùng
np.savez(TAM / "chia_cd.npz", **{f"{k:02d}__{t}": np.flatnonzero(S[k] & m if m < 4 else S[k] == 4).astype(np.int32) for k in range(10) for t, m in (("1", 1), ("2", 2), ("test", 4))})
CHIA = Path(os.environ.get("DG37_CHIA", TAM / "chia_cd.npz"))
if CHE_DO == "day_du":
    import pandas as pd
    assert hashlib.sha256("".join(pd.read_csv(DU_LIEU / "anh.csv", dtype=str).sha256).encode()).hexdigest() == v["ma_danh_sach_anh"], "Danh sách ảnh khác với lúc chia."

KQ = LAM / "dg37_goi_V_ket_qua"
(KQ / CHE_DO).mkdir(parents=True, exist_ok=True)
for cu in tim("dg37_goi_V_ket_qua", False):      # lấy lại các lượt đã xong của lần trước
    for d in sorted(x.parent for x in (cu / CHE_DO).glob("*/metrics.json")):
        if not (KQ / CHE_DO / d.name / "metrics.json").is_file():
            shutil.copytree(d, KQ / CHE_DO / d.name, dirs_exist_ok=True)
SO_CAP = int(os.environ.get("DG37_SO_CAP", gv.SO_CAP))
LUOT = gv.ds_luot(SO_CAP)
HAN = T0 + (GIO_CON_LAI - CHUA_LAI) * 3600
CH = {"che_do": CHE_DO, "ma_goi": goi, "ma_chia": v["ma_chia"], "ma_ke_hoach": MA_KE_HOACH, "ma_nguon": cd.ma_tep("dg37_goi_V.py"), "ma_nguon_cd": cd.ma_tep("dg37_goi_cd.py"), "du_lieu": str(DU_LIEU), "chia": str(CHIA), "goc_bo": GOC, "tam": str(TAM), "ra": str(KQ), "han": HAN, "so_gpu": SO_GPU, "so_cap": SO_CAP, "so_tien_trinh": int(os.environ.get("DG37_TIEN_TRINH", 0)) or None}
Path("cau_hinh_goi_V.json").write_text(json.dumps(CH, ensure_ascii=False), encoding="utf-8")
print("Mã gói:", goi, "| mã chia:", v["ma_chia"], "| mã kế hoạch:", MA_KE_HOACH, "| số GPU:", SO_GPU)
if SO_GPU == 1:
    print("CHÚ Ý: chỉ có một GPU nên chạy được chừng một nửa. Nếu còn kịp, dừng lại, đổi Accelerator thành GPU T4 x2 rồi chạy lại.")
print("Lượt đã có sẵn:", len(list((KQ / CHE_DO).glob("*/metrics.json"))), "| mọi lượt phải xong trước phút thứ", round((HAN - T0) / 60))


def chay(*viec):
    """Chạy các lệnh cùng lúc, mỗi lệnh một GPU, in nhật ký ngay khi có."""
    P = []
    for g, x in enumerate(viec):
        nk = open(TAM / f"nhat_ky_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **({"CUDA_VISIBLE_DEVICES": str(g)} if SO_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_goi_V.py", *x, "--cau_hinh", "cau_hinh_goi_V.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
    while True:
        song = [p.poll() is None for p, _ in P]
        for g, (_, doc) in enumerate(P):
            for dong in doc.read().splitlines():
                print(f"[{g}] {dong}" if len(P) > 1 else dong, flush=True)
        if not any(song):
            break
        time.sleep(1)
    print(f"— {(time.time() - T0) / 60:.1f} phút kể từ đầu phiên")
    return [p.returncode for p, _ in P]
# %% [markdown]
## Bước 1. Đọc ảnh
# %%
if any(chay(["anh"])):
    raise RuntimeError("Bước đọc ảnh bị lỗi, xem nhật ký ngay phía trên. Chụp lại để kiểm tra.")
# %% [markdown]
## Bước 2. Thử vài chục bước và ước tính giờ
# %%
if any(chay(["do"])):
    raise RuntimeError("Bước thử bị lỗi, xem nhật ký ngay phía trên. Chụp lại để kiểm tra.")
u = json.loads((TAM / CHE_DO / "uoc_tinh.json").read_text(encoding="utf-8"))["giay_moi_luot"][gv.CH]
SO_VONG = int(max(HAN - time.time(), 0) // (1.1 * u * (1 if SO_GPU > 1 else 2)))
print(f"Mỗi lượt khoảng {u / 60:.0f} phút, còn {(HAN - time.time()) / 60:.0f} phút: chạy được khoảng {min(SO_VONG, SO_CAP)} cách chia.")
# %% [markdown]
## Bước 3. Huấn luyện
# %%
shutil.rmtree(TAM / CHE_DO / "khoa", ignore_errors=True)
MA_LOI = chay(*[["chay", "--gpu", str(g)] for g in range(max(SO_GPU, 1))])
# %% [markdown]
## Bước 4. Đóng gói
# %%
co = {x for x in LUOT if (KQ / CHE_DO / gv.ten_luot(*x) / "metrics.json").is_file()}
du = [k for k in range(SO_CAP) if {(k, gv.CH, 1), (k, gv.CH, 2)} <= co]
shutil.make_archive(str(LAM / "dg37_goi_V"), "zip", KQ / CHE_DO)      # luôn đóng gói phần đã xong, kể cả khi có lỗi
z = LAM / "dg37_goi_V.zip"
if any(MA_LOI):
    raise RuntimeError(f"Có lượt bị lỗi, mới xong {len(co)} lượt. Chụp phần nhật ký có chữ Error ở trên để kiểm tra.")
print(f"XONG NOTEBOOK 12: đủ hai lượt ở {len(du)} cách chia {du}, sau {(time.time() - T0) / 60:.0f} phút. Vào thẻ Output, tải dg37_goi_V.zip ({z.stat().st_size / 1e6:.0f} MB).")
