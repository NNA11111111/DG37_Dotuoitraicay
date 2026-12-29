# %% [markdown]
# DG37 · Notebook 11: dựng trang xem nhãn của 123 ảnh

Chạy bằng **CPU** (Accelerator: None), vài phút. Không huấn luyện, không tốn giờ GPU.

**Gắn vào trước khi chạy** (nút *Add Input* bên phải), ba bộ:
1. `sriramr/fruits-fresh-and-rotten-for-classification`
2. `swoyam2609/fresh-and-stale-classification`
3. `muhriddinmuxiddinov/fruits-and-vegetables-dataset`

Bấm **Save Version → Save & Run All (Commit)**. Khi xong, dòng cuối in `XONG NOTEBOOK 11`. Vào thẻ **Output**, tải `dg37_xem_nhan.html` về máy rồi mở bằng Chrome hoặc Edge.

**Để notebook ở chế độ Private**, đừng đăng tệp lên mạng: có bộ ảnh không ghi giấy phép.
# %% tep xem_nhan_danh_sach.csv
# %% tep trang_xem_nhan.html
# %%
import base64, csv, hashlib, io, json, os, time
from pathlib import Path
from PIL import Image, ImageOps

T0 = time.time(); MA_KE_HOACH, MA_DANH_SACH = "@@KE_HOACH@@", "@@DANH_SACH@@"; CANH = 720
VAO, RA = Path(os.environ.get("DG37_VAO", "/kaggle/input")), Path(os.environ.get("DG37_RA", "/kaggle/working")); RA.mkdir(parents=True, exist_ok=True)
BO = {"sriramr": "sriramr/fruits-fresh-and-rotten-for-classification", "swoyam2609": "swoyam2609/fresh-and-stale-classification", "muhriddin": "muhriddinmuxiddinov/fruits-and-vegetables-dataset"}
with open(os.environ.get("DG37_DANH_SACH", "xem_nhan_danh_sach.csv"), encoding="utf-8", newline="") as f:
    DS = list(csv.DictReader(f))


def tim(bo, sau=5):
    """Tìm thư mục của một bộ mà không phụ thuộc cách Kaggle đặt đường dẫn: thư mục nào chứa đúng tệp cần tìm thì lấy."""
    mau = next(r["tep"] for r in DS if r["bo"] == bo); lop = [VAO]
    for _ in range(sau):
        for d in lop:
            if (d / mau).is_file():
                return d
        lop = [c for d in lop for c in (sorted(d.iterdir()) if d.is_dir() else []) if c.is_dir()][:400]
    return None


GOC = {}
for bo, ten in BO.items():
    GOC[bo] = tim(bo)
    if GOC[bo] is None:      # quên Add Input: thử nhờ kagglehub gắn hộ
        try:
            import kagglehub
            d = Path(kagglehub.dataset_download(ten)); GOC[bo] = d if (d / next(r["tep"] for r in DS if r["bo"] == bo)).is_file() else None
        except Exception as e:
            print("kagglehub không gắn được:", type(e).__name__, str(e)[:150])
    if GOC[bo] is None:
        raise FileNotFoundError(f"Chưa gắn bộ {ten}. Bấm Add Input, tìm đúng tên này rồi chạy lại.")
    print(f"{bo:12s} {GOC[bo]}")


def dong_goi(r):
    """Đọc một ảnh, kiểm đúng mã băm, thu nhỏ nếu lớn. Trả về chuỗi dùng thẳng trong trang, hoặc câu báo lỗi."""
    p = GOC[r["bo"]] / r["tep"]
    if not p.is_file():
        return None, f"thiếu tệp {r['bo']}/{r['tep']}"
    b = p.read_bytes()
    if hashlib.sha256(b).hexdigest() != r["sha256"]:
        return None, f"tệp đã đổi nội dung {r['bo']}/{r['tep']}"
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(b)))
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA"); nen = Image.new("RGBA", im.size, "white"); nen.alpha_composite(im); im = nen
    im = im.convert("RGB"); im.thumbnail((CANH, CANH), Image.Resampling.LANCZOS); o = io.BytesIO(); im.save(o, "JPEG", quality=90, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(o.getvalue()).decode(), None


KQ = [dong_goi(r) for r in DS]; loi = [e for _, e in KQ if e]
if loi:
    raise RuntimeError(f"KHÔNG ĐẠT: {len(loi)} ảnh có vấn đề, ví dụ {loi[:3]}. Chép dòng này để kiểm tra.")
goi = {"ma_ke_hoach": MA_KE_HOACH, "ma_danh_sach": MA_DANH_SACH, "anh": [[r["ma"], a] for r, (a, _) in zip(DS, KQ)]}
trang = Path("trang_xem_nhan.html").read_text(encoding="utf-8"); assert trang.count("@@DU_LIEU@@") == 1
f = RA / "dg37_xem_nhan.html"; f.write_text(trang.replace("@@DU_LIEU@@", json.dumps(goi, ensure_ascii=False).replace("<", "\\u003c")), encoding="utf-8")
for t in ("xem_nhan_danh_sach.csv", "trang_xem_nhan.html"):      # danh sách có tên thư mục, tức là có nhãn: không để ở Output cho khỏi mở nhầm
    if RA == Path("/kaggle/working"): Path(t).unlink(missing_ok=True)
print(f"{len(DS)} ảnh, đúng mã băm hết. Mã kế hoạch {MA_KE_HOACH}, mã danh sách {MA_DANH_SACH}")
print(f"XONG NOTEBOOK 11 sau {time.time() - T0:.0f} giây. Vào thẻ Output, tải dg37_xem_nhan.html ({f.stat().st_size / 1e6:.1f} MB).")
