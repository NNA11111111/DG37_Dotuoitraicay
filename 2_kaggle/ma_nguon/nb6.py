# %% [markdown]
# DG37 · Notebook 6 (Gói E): dò lại ảnh trùng

Máy tìm những ảnh giống nhau nhất rồi so từng cặp: thử mọi góc xoay, lật gương, cỡ và độ dịch, sau đó so chi tiết ảnh. **Không huấn luyện mô hình nào.**

**Cài đặt bên phải:** Accelerator **GPU T4 x2**, Internet **On** (để tải DINOv2).

**Gắn vào (Add Input), đủ bốn mục như notebook 4:**
1. `dg37-goi1` (mục *Your Work*)
2. `sriramr/fruits-fresh-and-rotten-for-classification`
3. `swoyam2609/fresh-and-stale-classification`
4. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`

Bấm **Save Version → Save & Run All (Commit)**. Khi xong, dòng cuối in `XONG NOTEBOOK 6`. Vào thẻ **Output**, tải `dg37_goi_E.zip`.

Kết quả chỉ có mã số cặp ảnh và điểm giống nhau, không có ảnh. Kế hoạch tính đã khóa trước khi chạy: `1_du_lieu/KE_HOACH_GOI_E.md`.
# %%
MA_KE_HOACH = "@@KE_HOACH@@"   # mã của bản kế hoạch đã khóa trước khi chạy, đừng sửa
MA_GOI = "bd1ea6036a60c50c"    # mã gói dữ liệu của notebook 3
# %% tep dg37_do_trung.py
# %% tep soat_cap_danh_sach.csv
# %%
import json, os, shutil, subprocess, sys, time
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
    thieu.append("dg37-goi1 (mục Your Work)")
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
TAM = Path(os.environ.get("DG37_TAM") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_goi_E"
TAM.mkdir(parents=True, exist_ok=True)
KQ = LAM / "dg37_goi_E"
KQ.mkdir(parents=True, exist_ok=True)
for cu in TAM.glob("tim_*.npz"):
    cu.unlink()
print("Mã gói:", goi, "| mã kế hoạch:", MA_KE_HOACH, "| số GPU:", SO_GPU, "| đĩa tạm còn", shutil.disk_usage(TAM).free // 2**30, "GB")
Path("cau_hinh_goi_E.json").write_text(json.dumps({"du_lieu": str(DU_LIEU), "goc_bo": GOC, "tam": str(TAM), "ra": str(KQ)}, ensure_ascii=False), encoding="utf-8")


def chay(*viec):
    """Chạy các lệnh cùng lúc, mỗi lệnh một GPU, in nhật ký ngay khi có."""
    P = []
    for g, v in enumerate(viec):
        nk = open(TAM / f"nhat_ky_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "OPENBLAS_NUM_THREADS": "1" if v[0] in ("anh", "cap") else "4", **({"CUDA_VISIBLE_DEVICES": str(g)} if SO_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_do_trung.py", *v, "--cau_hinh", "cau_hinh_goi_E.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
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
## Bước 1. Đọc ảnh
# %%
chay(["anh"])
# %% [markdown]
## Bước 2. Tìm ảnh giống nhau nhất bằng DINOv2
# %%
chay(["dino"])
# %% [markdown]
## Bước 3. Tìm cách xoay, lật, dịch để hai ảnh khớp nhau nhất
# %%
n = max(SO_GPU, 1)
chay(*[["tim", "--gpu", str(g), "--so_gpu", str(n)] for g in range(n)])
# %% [markdown]
## Bước 4. So chi tiết từng cặp
# %%
chay(["cap"])
# %% [markdown]
## Bước 5. Đóng gói
# %%
import pandas as pd
sys.path.insert(0, os.getcwd())
import dg37_do_trung as dt

nd = pd.read_csv(DU_LIEU / "anh.csv", dtype=str)
x = pd.read_csv(KQ / "cap_da_so.csv.gz")
ng = dt.nguong(x, nd)
tt = {"ma_ke_hoach": MA_KE_HOACH, "ma_goi": goi, "ma_nguon": dt.ma_tep("dg37_do_trung.py"), "so_anh": len(nd), "so_cap": len(x), "bo_vi_het_gio": int((KQ / "bo_vi_het_gio.txt").read_text()), "nguong": ng, "so_gpu": SO_GPU, "phut": round((time.time() - T0) / 60, 1)}
(KQ / "tom_tat_goi_E.json").write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")
shutil.make_archive(str(LAM / "dg37_goi_E"), "zip", KQ)
z = LAM / "dg37_goi_E.zip"
print("Ngưỡng tính tự động:", ng)
print(f"{len(nd):,} ảnh, {len(x):,} cặp đã so, trong đó {int(dt.la_cung_anh(x, ng['diem']).sum()):,} cặp được coi là cùng một ảnh.")
print(f"XONG NOTEBOOK 6 sau {(time.time() - T0) / 60:.0f} phút. Vào thẻ Output, tải dg37_goi_E.zip ({z.stat().st_size / 1e6:.0f} MB).")
