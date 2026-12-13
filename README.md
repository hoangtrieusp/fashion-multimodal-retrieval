# Fashion Multimodal Retrieval

Module tìm kiếm sản phẩm thời trang đa phương thức (chữ tiếng Việt, ảnh chụp thực tế, tìm phom dáng xuyên màu, đổi màu CIR và lọc ảnh ngoài miền OOD), đóng gói chạy trực tiếp bằng **ONNX Runtime trên CPU** (không cần PyTorch hay GPU khi triển khai).

## 1. Liên kết trong hệ thống tổng thể

Repo này là **dịch vụ AI độc lập (Model 1)** phục vụ tính năng tìm kiếm cho hệ thống thương mại điện tử thời trang đa kênh:

- **Triển khai suy luận (Inference Service)**: Chạy trên **Hugging Face Spaces Free** (`2 vCPU`, `16 GB RAM`) qua FastAPI + ONNX Runtime FP32.
- **Kết nối Backend chính**: Backend chính (Render Free `512 MB RAM`) không chạy trực tiếp mô hình AI mà gọi HTTP API sang dịch vụ này để lấy vector/kết quả xếp hạng.
- **Lưu trữ Vector (Database)**: Đồng bộ vector `768` chiều dạng `halfvec(768)` vào bảng `product_images` trên **Supabase PostgreSQL (`pgvector`)**. Với `733` biến thể ảnh hiện tại, tổng dung lượng chỉ mục khoảng `3.4 MB` và truy vấn bằng tích vô hướng chính xác (`< 2 ms`).
- **Nguồn dữ liệu đầu vào**: Đọc ở chế độ chỉ đọc (read-only) từ thư mục snapshot catalog đã chuẩn hóa (`300` sản phẩm, `8` danh mục, `733` ảnh WebP, `16` màu chuẩn).

## 2. Kiến trúc mô hình

Hệ thống dùng kiến trúc **Dual-Head + Hybrid Retrieval** chạy hoàn toàn bằng FP32 ONNX:

1. **Backbone chính (`wise_ft_a50`)**: Trộn 50/50 trọng số (WiSE-FT) giữa `google/siglip2-base-patch16-384` và `srpone/zooclaw-fashionsiglip2`, tách thành 2 file `wise_ft_a50_vision_fp32.onnx` (`355.7 MB`) và `wise_ft_a50_text_fp32.onnx` (`1,077.1 MB`).
2. **Tiền xử lý ảnh**: Đệm nền xám studio `RGB(232, 231, 230)` về khung `1:1` (`studio_pad`) để giữ nguyên tỷ lệ `3:4`, kết hợp trung bình vector ảnh gốc và ảnh lật ngang lúc index catalog (Offline HFlip).
3. **Layer tự huấn luyện (`silhouette_adapter.onnx`, `0.39 MB`)**: Khối `ResidualBottleneckAdapter (768 -> 64 -> 768)` tách màu khỏi phom dáng, dùng riêng cho tìm xuyên màu, đổi màu CIR và lọc ảnh ngoài miền (OOD).
4. **Nhánh phụ Vision (`moda_vision_fp32.onnx`, `354.5 MB`)**: Nhánh ảnh `224×224` của `HopitAI/moda-fashion-distilled`, ghép điểm `20%` khi tìm bằng ảnh chụp điện thoại/ảnh chụp màn hình.
5. **Truy xuất lai Tiếng Việt (`vn_query_parser.py` + `BM25F`)**: Chuẩn hóa tiếng Việt không dấu/lỗi gõ, đảo phủ định (`"không họa tiết"` → `"trơn"`), kết hợp điểm T2I (`50%`) + BM25F (`30%`) + điểm thuộc tính mềm.

### Tóm tắt kết quả đánh giá

Đánh giá trên bộ kiểm thử đóng băng `eval_data/eval_manifest_v1.json` (các layer học thêm kiểm chứng bằng 5-fold CV theo `product_id` trên sản phẩm chưa từng thấy):

| Tác vụ kiểm thử | Kết quả đạt được | Độ trễ đo trên 2 vCPU (`p50`) |
| :--- | :--- | :--- |
| Tìm bằng ảnh chụp / Shopee (360 ảnh) | `Var R@1 = 0.9056` (`T3_hard = 0.7667`) | `~1.67 s` |
| Tìm bằng chữ tiếng Việt (200 truy vấn) | `nDCG@10 = 0.8322`, `MRR@10 = 0.9183` | `~135 ms` |
| Tìm phom dáng xuyên màu (433 ảnh) | `R@1 = 0.7367` | `< 1 ms` (catalog) |
| Đổi màu CIR (400 cặp) | `Var R@1 = 0.8375`, `R@5 = 0.9775` (`CopyTrap = 0%`) | `< 1 ms` (catalog) |
| Lọc ảnh ngoài miền OOD (120 mẫu) | `Image AUROC = 0.9974` | Gộp trong bước ảnh |

## 3. Cấu trúc thư mục

```text
fashion-multimodal-retrieval/
├── src/fashion_retrieval/
│   ├── __init__.py          # Export FashionRetrievalEngine & vn_query_parser
│   ├── catalog.py           # Đọc snapshot catalog (read-only)
│   ├── preprocessing.py     # Tiền xử lý ảnh studio_pad & chuẩn hóa tensor
│   ├── vn_query_parser.py   # Chuẩn hóa & tách thuộc tính truy vấn tiếng Việt
│   └── inference.py         # Động cơ suy luận ONNX thuần (không dùng PyTorch)
├── tests/
│   └── test_inference_e2e.py
├── artifacts/
│   ├── catalog_embeddings.parquet  # Vector tiền tính toán cho 733 ảnh (8.21 MB)
│   ├── golden_parity.json          # Kết quả đối chiếu sai số ONNX vs PyTorch
│   ├── tokenizer/                  # Tokenizer SigLIP2 (chạy bằng thư viện tokenizers)
│   └── onnx/                       # Chứa 4 file .onnx (được ignore khỏi Git)
├── experiments/                    # Các file JSON tổng hợp kết quả benchmark
├── eval_data/eval_manifest_v1.json # Manifest bộ dữ liệu kiểm thử
└── pyproject.toml
```

## 4. Hướng dẫn cài đặt và chạy lại

### Yêu cầu môi trường
- Python `3.12+` và [uv](https://docs.astral.sh/uv/) (hoặc `pip`).
- Chỉ cần CPU để chạy suy luận (`onnxruntime`, `tokenizers`, `pillow`, `numpy`, `pyarrow`, `rank-bm25`).

### Bước 1: Cài đặt thư viện
```bash
git clone https://github.com/hoangtrieusp/fashion-multimodal-retrieval.git
cd fashion-multimodal-retrieval
uv sync --python 3.12
```

### Bước 2: Tải file trọng số ONNX (`v1.0.0`)
Các file `.onnx` có dung lượng lớn (~`1.79 GB`) được lưu tại [Hugging Face Hub (`Ty-one/fashion-multimodal-retrieval`)](https://huggingface.co/Ty-one/fashion-multimodal-retrieval) và bản sao tại [GitHub Release `v1.0.0`](https://github.com/hoangtrieusp/fashion-multimodal-retrieval/releases/tag/v1.0.0).

Tải nhanh từ Hugging Face Hub:
```bash
uv run hf download Ty-one/fashion-multimodal-retrieval --include "artifacts/onnx/*" --local-dir .
```

Hoặc tải từ GitHub Release bằng GitHub CLI (`gh`):
```bash
gh release download v1.0.0 -R hoangtrieusp/fashion-multimodal-retrieval -p "*.onnx" -D artifacts/onnx
```

Hoặc tải thủ công 4 file và đặt vào thư mục `artifacts/onnx/`:
- `wise_ft_a50_vision_fp32.onnx` (`355.7 MB`)
- `wise_ft_a50_text_fp32.onnx` (`1,077.1 MB`)
- `moda_vision_fp32.onnx` (`354.5 MB`)
- `silhouette_adapter.onnx` (`0.39 MB`)

### Bước 3: Chạy thử tìm kiếm bằng Python
```python
from fashion_retrieval import FashionRetrievalEngine

engine = FashionRetrievalEngine(num_threads=2)

# 1. Tìm bằng chữ tiếng Việt
res_text = engine.search_text("ao thun den tron khong hoa tiet", top_k=5)
for hit in res_text["hits"]:
    print(hit.product_id, hit.name, hit.score)

# 2. Tìm bằng ảnh chụp (tự động kiểm tra ảnh ngoài miền OOD)
res_img = engine.search_image("path/to/photo.jpg", top_k=5, mode="exact")
print("is_ood:", res_img["is_ood"], "top1:", res_img["hits"][0].name)

# 3. Đổi màu trên một ảnh có sẵn trong catalog (CIR)
res_cir = engine.search_cir(source_image_id="<image_id>", modifier_text="màu trắng", top_k=5)

# 4. Tạo vector cho sản phẩm mới nhập kho (không cần train lại)
vecs = engine.encode_new_product_image("path/to/new_item.webp")
```

### Bước 4: Kiểm thử nhanh đầu-cuối (Windows PowerShell)
```powershell
$env:PYTHONPATH="src"
$env:PYTHONIOENCODING="utf-8"
.venv\Scripts\python.exe -c "from fashion_retrieval import FashionRetrievalEngine; e = FashionRetrievalEngine(); print(e.search_text('ao so mi trang')['hits'][0])"
```
