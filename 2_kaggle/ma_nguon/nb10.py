# %% [markdown]
# DG37 · Notebook 10 (Gói H): cách chia gốc của bộ A và B, và học lâu hơn

80 lượt huấn luyện:
- **H1** (60): ResNet18 và MobileNetV2 trên thư mục train/test có sẵn của bộ A và bộ B: có ảnh họ hàng của ảnh test trong train, không có, và train nguyên bản
- **H2** (20): ResNet18 24 lớp trên cách chia của Thí nghiệm 3, học 45 epoch, có tập kiểm định

**Cài đặt bên phải:** Accelerator **GPU T4 x2**, Internet **On**.

**Gắn vào (Add Input), đủ bốn mục như notebook 7 và 9:**
1. `dg37-goi1`, hoặc notebook `dg37-3-du-lieu-goi1` (mục *Your Work*)
2. `sriramr/fruits-fresh-and-rotten-for-classification`
3. `swoyam2609/fresh-and-stale-classification`
4. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`
5. Chỉ khi chạy tiếp lần trước: kết quả của chính notebook 10 này

Bấm **Save Version → Save & Run All (Commit)**. Dòng cuối in `XONG NOTEBOOK 10` là đủ. Nếu in `CHƯA ĐỦ` thì làm theo hướng dẫn ở dòng đó: lượt nào xong đã được lưu, lần sau chỉ chạy phần còn thiếu.

Kế hoạch tính đã khóa trước khi chạy, nguyên văn nằm trong ô ngay dưới mã kế hoạch.
# %%
MA_KE_HOACH = "@@KE_HOACH@@"   # mã của bản kế hoạch đã khóa trước khi chạy, đừng sửa
MA_GOI = "bd1ea6036a60c50c"    # mã gói dữ liệu của notebook 3
SO_GIO = 11.3                  # mọi lượt phải xong trước giờ này (phiên Kaggle dài tối đa 12 giờ)
# %% tep KE_HOACH_GOI_H.md
# %% tep dg37_huan_luyen.py
# %% tep dg37_goi1_phan_tich.py
# %% tep dg37_goi1_huan_luyen.py
# %% tep dg37_goi_cd.py
# %% tep dg37_goi_G.py
# %% tep dg37_goi_H.py
# %% tep chia_h.b64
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
TAM = Path(os.environ.get("DG37_TAM") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_goi_H"
TAM.mkdir(parents=True, exist_ok=True)
if shutil.disk_usage(TAM).free < 20 * 2**30 and CHE_DO == "day_du":
    raise OSError("Cần khoảng 20 GB đĩa tạm.")

# cách chia mang sẵn trong notebook, kiểm lại bằng mã băm
import numpy as np
sys.path.insert(0, os.getcwd())
import dg37_goi_H as gh
assert hashlib.sha256((Path("KE_HOACH_GOI_H.md").read_text(encoding="utf-8").rstrip() + "\n").encode()).hexdigest()[:16] == MA_KE_HOACH, "Bản kế hoạch trong notebook khác bản đã khóa."
v = json.loads(Path("chia_h.b64").read_text(encoding="utf-8"))
raw = base64.b64decode(v["du_lieu"])
assert hashlib.sha256(raw).hexdigest() == v["sha256"], "Phần cách chia bị hỏng, tải lại notebook từ đầu."
raw, n = lzma.decompress(raw), v["so_anh"]
S = np.frombuffer(raw[:24 * n], np.uint8).reshape(24, n)      # 10 hàng Thí nghiệm 3 (1 train 1, 2 train 2, 4 ảnh chấm, 8 kiểm định), 10 hàng chia đôi A0-A4, B0-B4 (1, 2), 4 hàng số tệp trong train/test gốc của A, B
D = {"cum": np.frombuffer(raw[24 * n:], "<i4")}
for k in range(10):
    D.update({f"{k:02d}__1": S[k] & 1, f"{k:02d}__2": S[k] & 2, f"cham__{k:02d}": S[k] & 4, f"val__{k:02d}": S[k] & 8, f"{'AB'[k // 5]}{k % 5}__1": S[10 + k] & 1, f"{'AB'[k // 5]}{k % 5}__2": S[10 + k] & 2})
D = {t: x if t == "cum" else np.flatnonzero(x).astype(np.int32) for t, x in D.items()}
D.update({f"{b}__goc_{t}_tep": np.repeat(np.arange(n), S[20 + 2 * i + j]).astype(np.int32) for i, b in enumerate("AB") for j, t in enumerate(("train", "test"))})
np.savez(TAM / "chia_h.npz", **D)
CHIA = Path(os.environ.get("DG37_CHIA", TAM / "chia_h.npz"))
if CHE_DO == "day_du":
    import pandas as pd
    assert hashlib.sha256("".join(pd.read_csv(DU_LIEU / "anh.csv", dtype=str).sha256).encode()).hexdigest() == v["ma_danh_sach_anh"], "Danh sách ảnh khác với lúc chia."

KQ = LAM / "dg37_goi_H_ket_qua"
(KQ / CHE_DO).mkdir(parents=True, exist_ok=True)
for cu in tim("dg37_goi_H_ket_qua", False):      # lấy lại các lượt đã xong của lần trước
    for d in sorted(x.parent for x in (cu / CHE_DO).glob("*/metrics.json")):
        if not (KQ / CHE_DO / d.name / "metrics.json").is_file():
            shutil.copytree(d, KQ / CHE_DO / d.name, dirs_exist_ok=True)
SO_DOI, SO_CAP = int(os.environ.get("DG37_SO_DOI", gh.SO_DOI)), int(os.environ.get("DG37_SO_CAP", gh.SO_CAP))
LUOT = gh.ds_luot(SO_DOI, SO_CAP)
CAN = len(LUOT)
CH = {"che_do": CHE_DO, "ma_goi": goi, "ma_chia": v["ma_chia"], "ma_chia_h": v["ma_chia_h"], "ma_ke_hoach": MA_KE_HOACH, "ma_nguon": gh.cd.ma_tep("dg37_goi_H.py"), "du_lieu": str(DU_LIEU), "chia": str(CHIA), "goc_bo": GOC, "tam": str(TAM), "ra": str(KQ), "han": T0 + SO_GIO * 3600, "so_doi": SO_DOI, "so_cap": SO_CAP, "so_tien_trinh": int(os.environ.get("DG37_TIEN_TRINH", 0)) or None}
Path("cau_hinh_goi_H.json").write_text(json.dumps(CH, ensure_ascii=False), encoding="utf-8")
print("Mã gói:", goi, "| mã chia:", v["ma_chia"], v["ma_chia_h"], "| mã kế hoạch:", MA_KE_HOACH, "| số GPU:", SO_GPU)
print("Lượt đã có sẵn:", len(list((KQ / CHE_DO).glob("*/metrics.json"))), "/", CAN)


def chay(*viec):
    """Chạy các lệnh cùng lúc, mỗi lệnh một GPU, in nhật ký ngay khi có."""
    P = []
    for g, x in enumerate(viec):
        nk = open(TAM / f"nhat_ky_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **({"CUDA_VISIBLE_DEVICES": str(g)} if SO_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_goi_H.py", *x, "--cau_hinh", "cau_hinh_goi_H.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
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
## Bước 2. Thử từng mạng vài chục bước và ước tính giờ
# %%
if any(chay(["do"])):
    raise RuntimeError("Bước thử bị lỗi, xem nhật ký ngay phía trên. Chụp lại để kiểm tra.")
u = json.loads((TAM / CHE_DO / "uoc_tinh.json").read_text(encoding="utf-8"))["giay_moi_luot"]
con = ["|".join(gh.loai_luot(x)) for x in LUOT if not (KQ / CHE_DO / gh.ten_luot(*x) / "metrics.json").is_file()]
print(f"Còn {len(con)} lượt, ước tính khoảng {sum(u[ch] for ch in con) / 3600 / max(SO_GPU, 1):.1f} giờ.")
# %% [markdown]
## Bước 3. Huấn luyện
# %%
shutil.rmtree(TAM / CHE_DO / "khoa", ignore_errors=True)
MA_LOI = chay(*[["chay"]] * max(SO_GPU, 1))
# %% [markdown]
## Bước 4. Đóng gói
# %%
co = len([1 for x in LUOT if (KQ / CHE_DO / gh.ten_luot(*x) / "metrics.json").is_file()])
shutil.make_archive(str(LAM / "dg37_goi_H"), "zip", KQ / CHE_DO)      # luôn đóng gói phần đã xong, kể cả khi có lỗi
z = LAM / "dg37_goi_H.zip"
if any(MA_LOI):
    raise RuntimeError(f"Có lượt bị lỗi, mới xong {co}/{CAN} lượt. Chụp phần nhật ký có chữ Error ở trên để kiểm tra.")
if co < CAN:
    print(f"CHƯA ĐỦ: mới xong {co}/{CAN} lượt. Mở lại notebook, Add Input → Your Work → chọn chính notebook 10 này, rồi Save Version → Save & Run All (Commit) lần nữa.")
else:
    print(f"XONG NOTEBOOK 10: đủ {CAN} lượt sau {(time.time() - T0) / 3600:.1f} giờ. Vào thẻ Output, tải dg37_goi_H.zip ({z.stat().st_size / 1e6:.0f} MB).")
