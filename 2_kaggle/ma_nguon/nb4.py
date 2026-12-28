# %% [markdown]
# DG37 · Notebook 4 (Gói 1): huấn luyện 190 lượt

- **Phần 1**, hợp A + B + C: 10 cặp chia × 2 kiểu train (rò, sạch) × 5 cấu hình = 100 lượt.
- **Phần 2**, riêng bộ A: 10 phần × 3 kiểu train (có bản sao, khác ảnh chụp, cách trên 60 giây) × 3 cấu hình = 90 lượt.

**Cài đặt bên phải:** Accelerator **GPU T4 x2**, Internet **On**.

**Gắn vào (Add Input):**
1. Bộ riêng tư `dg37-goi1`, tạo từ tệp `dg37_goi1_du_lieu.zip` của notebook 3
2. Ba bộ ảnh như ở notebook 3
3. Chỉ khi chạy tiếp phiên trước: kết quả phiên bản trước của chính notebook 4 này

**Chạy hai lần:** lần đầu để `CHE_DO = "thu"` và bấm *Run All*. Thấy dòng `THỬ XONG` thì đổi thành `CHE_DO = "day_du"` rồi bấm **Save Version → Save & Run All (Commit)**.

Lượt nào xong được lưu ngay. Nếu phiên dừng giữa chừng, gắn kết quả cũ (mục 3) rồi chạy lại: lượt đã xong được bỏ qua.
# %%
CHE_DO = "thu"          # "thu" = chạy thử nhỏ; "day_du" = chạy chính thức
SO_GIO = 11              # sau chừng này giờ thì không mở lượt mới (phiên Kaggle dài tối đa 12 giờ)
MA_KE_HOACH = "@@KE_HOACH@@"   # mã của bản kế hoạch phân tích đã chốt trước khi chạy, đừng sửa
# %% tep dg37_huan_luyen.py
# %% tep dg37_goi1_phan_tich.py
# %% tep dg37_goi1_huan_luyen.py
# %%
import json, os, shutil, subprocess, sys, time
from pathlib import Path

T0 = time.time()
CHE_DO = os.environ.get("DG37_CHE_DO", CHE_DO)
assert CHE_DO in ("thu", "day_du"), 'CHE_DO phải là "thu" hoặc "day_du"'
VAO = Path(os.environ.get("DG37_VAO", "/kaggle/input"))
LAM = Path(os.environ.get("DG37_RA", "/kaggle/working"))
BO = {"sriramr": "sriramr/fruits-fresh-and-rotten-for-classification", "swoyam2609": "swoyam2609/fresh-and-stale-classification",
      "muhriddin": "muhriddinmuxiddinov/fruits-and-vegetables-dataset"}
SLUG = {v.split("/")[1] for v in BO.values()}


def tim(ten, la_tep, sau=8):
    """Mọi thư mục (hoặc tệp) mang tên này dưới /kaggle/input, không lục vào bên trong các bộ ảnh."""
    ra = []
    for d, con, tep in os.walk(VAO):
        if ten in (tep if la_tep else con):
            ra.append(Path(d) / ten)
        con[:] = [] if len(Path(d).relative_to(VAO).parts) >= sau else [x for x in con if x not in SLUG]
    return ra


f = [p.parent for p in tim("tom_tat_goi1.json", True) if (p.parent / "chia.npz").is_file()]
if len(f) != 1:
    raise FileNotFoundError(f"Cần gắn đúng một kết quả của notebook 3 (có tệp tom_tat_goi1.json). Đang thấy: {f}")
DU_LIEU = f[0]
TT = json.loads((DU_LIEU / "tom_tat_goi1.json").read_text(encoding="utf-8"))
GOC = {}
for b, dd in BO.items():
    p = tim(dd.split("/")[1], False)
    if not p and VAO == Path("/kaggle/input"):
        try:
            import kagglehub
            p = [Path(kagglehub.dataset_download(dd))]
        except Exception as e:
            print(f"Không tự gắn được {dd}: {e}")
    if not p:
        raise FileNotFoundError(f"Chưa gắn bộ {dd}")
    GOC[b] = str(p[0])
print("Mã gói:", TT["ma_goi"], "| mã kế hoạch:", MA_KE_HOACH, "| chế độ:", CHE_DO)

try:
    SO_GPU = sum(x.startswith("GPU ") for x in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines())
except FileNotFoundError:
    SO_GPU = 0
if not SO_GPU and not os.environ.get("DG37_CHO_CPU"):
    raise RuntimeError("Chưa bật GPU. Vào Settings → Accelerator → GPU T4 x2 rồi chạy lại.")
if os.environ.get("DG37_CHO_CPU"):
    SO_GPU = 0
print("Số GPU:", SO_GPU)

TAM = Path(os.environ.get("DG37_TAM") or max(("/kaggle/temp", "/tmp"), key=lambda p: shutil.disk_usage(p).free if os.path.isdir(p) else -1)) / "dg37_goi1"
TAM.mkdir(parents=True, exist_ok=True)
trong = shutil.disk_usage(TAM).free / 2**30
print(f"Đĩa tạm {TAM}: còn {trong:.0f} GB")
if CHE_DO == "day_du" and trong < 20:
    raise OSError("Cần khoảng 20 GB đĩa tạm.")

KQ = LAM / "dg37_goi1_ket_qua"
(KQ / CHE_DO).mkdir(parents=True, exist_ok=True)
for cu in tim("dg37_goi1_ket_qua", False):  # lấy lại các lượt của phiên trước
    for d in sorted(x.parent for x in (cu / CHE_DO).glob("*/metrics.json")):
        if not (KQ / CHE_DO / d.name / "metrics.json").is_file():
            shutil.copytree(d, KQ / CHE_DO / d.name, dirs_exist_ok=True)
CH = {"che_do": CHE_DO, "ma_goi": TT["ma_goi"], "ma_ke_hoach": MA_KE_HOACH, "du_lieu": str(DU_LIEU), "goc_bo": GOC, "tam": str(TAM), "ra": str(KQ), "han": T0 + SO_GIO * 3600,
      "so_cap": 10 if CHE_DO == "day_du" else 2, "so_phan_A": 10 if CHE_DO == "day_du" else 2}
CAN = 10 * CH["so_cap"] + 9 * CH["so_phan_A"]
print("Lượt đã có sẵn:", len(list((KQ / CHE_DO).glob("*/metrics.json"))), "/", CAN)
Path("cau_hinh_goi1.json").write_text(json.dumps(CH, ensure_ascii=False), encoding="utf-8")


def chay(*viec):
    """Chạy song song các lệnh, mỗi lệnh một GPU, in nhật ký ngay khi có."""
    P = []
    for g, v in enumerate(viec):
        nk = open(TAM / f"nhat_ky_{g}.txt", "w+", encoding="utf-8")
        mt = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **({"CUDA_VISIBLE_DEVICES": str(g)} if SO_GPU else {})}
        P.append((subprocess.Popen([sys.executable, "dg37_goi1_huan_luyen.py", *v, "--cau_hinh", "cau_hinh_goi1.json"], stdout=nk, stderr=subprocess.STDOUT, env=mt), open(nk.name, encoding="utf-8")))
    while True:
        song = [p.poll() is None for p, _ in P]
        for g, (_, doc) in enumerate(P):
            for dong in doc.read().splitlines():
                print(f"[{g}] {dong}" if len(P) > 1 else dong, flush=True)
        if not any(song):
            break
        time.sleep(1)
    if any(p.returncode for p, _ in P):
        raise RuntimeError("Có bước bị lỗi, xem nhật ký ngay phía trên.")
    print(f"— {(time.time()-T0)/60:.1f} phút kể từ đầu phiên")
# %% [markdown]
## Bước 1. Giải mã ảnh một lần
# %%
chay(["anh"])
# %% [markdown]
## Bước 2. Chạy phần thân đóng băng của hai mạng một lần
Dùng cho các cấu hình đóng băng và chỉ mở khối cuối, như notebook 2. ResNet18 học toàn mạng thì đọc thẳng ảnh.
# %%
V = [["mang", "--mang", "DINOv2"], ["mang", "--mang", "ResNet18"]]
if SO_GPU >= 2:
    chay(*V)
else:
    for v in V:
        chay(v)
if CHE_DO == "thu":
    chay(["do"])  # đo tốc độ thật để ước tính giờ
# %% [markdown]
## Bước 3. Huấn luyện
# %%
shutil.rmtree(TAM / CHE_DO / "khoa", ignore_errors=True)
chay(*[["chay", "--gpu", str(g)] for g in range(max(SO_GPU, 1))])
# %% [markdown]
## Bước 4. Tổng hợp
Phép phân tích đã chốt trước khi chạy, xem `KE_HOACH_PHAN_TICH_GOI1.md`.
# %%
chay(["langgieng"])
chay(["tonghop"])
co = len(list((KQ / CHE_DO).glob("*/metrics.json")))
goi = TAM / "goi"
shutil.rmtree(goi, ignore_errors=True)
shutil.copytree(KQ / CHE_DO, goi, ignore=shutil.ignore_patterns("*.pt", "*.part"))
shutil.make_archive(str(LAM / f"dg37_ket_qua_notebook_4_{CHE_DO}"), "zip", goi)
if co < CAN:
    print(f"CHƯA ĐỦ: mới có {co}/{CAN} lượt. Gắn kết quả phiên bản này làm Input rồi chạy lại.")
elif CHE_DO == "thu":
    u = json.loads((TAM / "thu" / "uoc_tinh.json").read_text(encoding="utf-8"))["giay"]
    gio = (u["abc"] + u["A"]) / 3600 / max(SO_GPU, 1)
    print(f"Ước tính lần chạy chính thức: khoảng {gio:.1f} giờ huấn luyện, thêm khoảng nửa giờ chuẩn bị.")
    print('THỬ XONG (điểm số ở bản thử không có ý nghĩa). Đổi CHE_DO = "day_du" rồi Save Version → Save & Run All (Commit).')
else:
    print(f"XONG NOTEBOOK 4: đủ {CAN} lượt. Tải dg37_ket_qua_notebook_4_day_du.zip về 3_ket_qua.")
