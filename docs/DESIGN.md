# DESIGN — Practice 3: Clustering (tự viết toàn bộ thuật toán bằng NumPy)

> File tóm tắt ngắn gọn: project này **làm gì**, **cấu trúc ra sao**, và **đã thực hiện được gì**.
> Chi tiết kỹ thuật xem `docs/PROJECT_STRUCTURE.md` và `docs/algorithm/*.md`.

## 1. Project làm gì?

Một project clustering hoàn chỉnh với **ràng buộc duy nhất: cấm sklearn/scipy/skimage/cv2** — mọi thuật toán (K-means, DBSCAN, Agglomerative, silhouette, Davies-Bouldin, scaler, chuyển màu RGB↔HSV↔LAB, vẽ dendrogram) đều tự cài bằng NumPy. Chỉ dùng numpy/pandas/matplotlib/seaborn/Pillow/pytest cho I/O và vẽ.

Gồm 2 phần chạy độc lập:

- **Phần A — Phân khúc khách hàng:** dataset `data/raw/Mall_Customers.csv` (200 khách) → EDA → scale → chạy 3 thuật toán qua lưới tham số → chấm điểm bằng silhouette/Davies-Bouldin → chọn model tốt nhất → vẽ biểu đồ → lưu model.
- **Phần B — Phân đoạn ảnh:** `data/images/sample.jpg` → resize 200px → K-means trên từng pixel ở 3 color space (RGB/HSV/LAB), thử nhiều K → ảnh phân đoạn + palette.

## 2. Cấu trúc & luồng hoạt động

```
data/raw + data/images          scripts/                 reports/ + save_models/ + logs/
        │                            │                            ▲
        ▼                            ▼                            │
   src/customer ──► Phần A      run_customer.py ──┐      figures/ results/ models/ logs
   src/image_seg ──► Phần B     run_image_seg... ──┘         ▲
        ▲                                         ┌───────────┘
        │                              data/processing/*.npz (đọc lại được)
   src/algorithms (tự viết bằng NumPy, dùng chung cho A và B)
   src/common     (logger, lưu/đọc .npz an toàn, không pickle)
```

**Phần A** (`python scripts/run_customer.py`), 7 bước:
`load CSV → EDA (missing/outlier IQR/biểu đồ) → clean + encode gender + scale → lưu data/processing → cluster 66 cấu hình → tính metric → lưu model + vẽ + lưu kết quả cụm`

**Phần B** (`python scripts/run_image_segmentation.py --k 5 --color-space LAB --k-list 2 3 5 8`), 5 bước:
`load+resize ảnh (PIL) → chuyển color space + flatten pixel → lưu data/processing → K-means trên pixel, thay bằng centroid → lưu model + vẽ lưới K/palette`

**Quy ước chung:** mọi model có `get_state()/from_state()` và lưu bằng `.npz` (`np.savez_compressed`, đọc `allow_pickle=False`, có kiểm tra tên lớp `__class__` khi nạp) → nạp lại model và `predict()` tiếp được mà không cần train lại.

## 3. Đã thực hiện được gì (kết quả cụ thể)

### Kiểm tra chất lượng code
- `pytest tests/ -v` → **74 test passed** (8 file test, mỗi thuật toán một file).
- `grep -rniE "sklearn|scipy|skimage|cv2" src scripts tests` → không có kết quả: đúng cam kết tự viết.

### Phần A — Mall Customers (200 khách, 3 feature đã scale)
- Chạy đủ **66 cấu hình**: K-means K=2..10 (kmeans++, n_init=10) + DBSCAN (eps 0.2–0.8 × min_samples 3/5/8) + Agglomerative (4 linkage × K=2..10) → bảng `reports/results/metrics_table.csv`.
- Silhouette cao nhất là **DBSCAN eps=0.4, min_samples=8 → 0.678**, nhưng gán **145/200 điểm là nhiễu** nên metric chỉ tính trên 55 điểm còn lại.
- Trong các cấu hình **bao phủ toàn bộ 200 khách**, tốt nhất là **K-means K=6: silhouette 0.427, Davies-Bouldin 0.828, inertia 133.87**; Agglomerative ward K=6 đạt 0.420. Elbow và dendrogram đều chỉ về K≈5–6.
- Profile 6 cụm K-means K=6 (file `reports/results/customers_with_clusters.csv` + biểu đồ trong `reports/figures/customer/`): ví dụ cụm 5 = 39 khách thu nhập cao (86.5 k$) chi tiêu cao (82.1) — "khách mục tiêu"; cụm 3 = 33 khách thu nhập cao nhưng chi tiêu thấp — "tiềm năng".

### Phần B — phân đoạn ảnh sample.jpg (resize 200×133 = 26.600 pixel)
- Ảnh hưởng của K (RGB): K=2 inertia 108.6M → K=5: 15.8M (các vùng tách rõ) → K=8: 2.79M. **K=5 là điểm cân bằng**.
- Ảnh hưởng color space ở K=5: **LAB cho biên mịn, tự nhiên nhất**; HSV kém hơn vì kênh H là góc (khoảng cách Euclid méo).
- Biểu đồ: `reports/figures/image_seg/` (side-by-side, k_grid, palette cho cả RGB/HSV/LAB).

### Sản phẩm lưu được (đọc lại được, đã kiểm tra round-trip trong demo.ipynb)
- `data/processing/`: `customers_processed.{csv,npz}`, `image_sample_{RGB,HSV,LAB}.{csv,npz}`.
- `save_models/customer/`: `scaler_standard.npz`, `kmeans_best.npz`, `dbscan_best.npz`, `agglomerative_best.npz`.
- `save_models/image_seg/`: `kmeans_k{2,3,5,8}_{RGB,HSV,LAB}.npz` (12 model).
- `reports/results/`: `metrics_table.csv` (66 dòng), `customers_with_clusters.csv` (200 khách + nhãn cụm).
- `reports/figures/`: 9 biểu đồ phần A + 9 biểu đồ phần B (+ 14 ảnh của demo notebook).
- `logs/`: mỗi lần chạy pipeline có file log riêng.
- `demo.ipynb` (sinh bởi `build_demo.py` ở gốc `Lab 3`): notebook demo end-to-end, trong đó nạp lại model từ `.npz` và kiểm tra `predict()` khớp với nhãn lúc lưu.

## 4. Cách chạy nhanh

```bash
cd practice3_clustering
pip install -r requirements.txt
pytest tests/ -v                                        # 74 passed
python scripts/run_customer.py                          # phần A (mặc định scaler=standard)
python scripts/run_image_segmentation.py --k 5 --color-space LAB --k-list 2 3 5 8   # phần B
```

## 5. Điểm cần lưu ý khi đọc code

- Không có pickle ở bất kỳ đâu — dữ liệu và model đều `.npz` với `allow_pickle=False`.
- Seaborn chỉ dùng để vẽ, **không bật KDE** (KDE của seaborn cần scipy).
- Gender chỉ mã hóa để phân tích/profile cụm, không đưa vào ma trận feature phân cụm.
- Outlier theo IQR chỉ *báo cáo*, không xóa (xem `preprocess.clean_data`).
