# Practice 3 — Clustering (tự viết toàn bộ thuật toán bằng NumPy)

Project gồm 2 phần trong cùng một project:

- **Phần A:** phân khúc khách hàng bán lẻ (Mall Customers) — EDA → scale → K-means / DBSCAN / Hierarchical → silhouette & Davies-Bouldin → trực quan hóa.
- **Phần B:** phân đoạn ảnh bằng K-means trên pixel (RGB/HSV/LAB), hiển thị ảnh gốc và ảnh phân đoạn cạnh nhau.

**Ràng buộc:** mọi thuật toán (K-means, K-means++, DBSCAN, Agglomerative 4 linkage, silhouette, Davies-Bouldin, Standard/MinMax scaler, chuyển RGB↔HSV↔LAB, toạ độ dendrogram) đều **tự viết bằng NumPy** — cấm scikit-learn, scipy, scikit-image, opencv. Chỉ dùng numpy/pandas/matplotlib/seaborn/Pillow/pytest (seaborn/PIL chỉ để vẽ và đọc ảnh).

## Cài đặt

```bash
pip install -r requirements.txt
```

## Cấu trúc thư mục

```
practice3_clustering/
├── docs/PROJECT_STRUCTURE.md      # đặc tả dự án
├── docs/algorithm/                # mô tả từng thuật toán (viết trước, code bám theo)
├── data/raw/Mall_Customers.csv    # dataset gốc (Kaggle, 200 khách)
├── data/images/sample.jpg         # ảnh cho phần B
├── data/processing/               # data sau xử lý: .csv để xem, .npz để đọc lại
├── save_models/                   # model đã train (.npz)
├── src/common/                    # data_io.py, model_io.py
├── src/algorithms/                # scalers, kmeans, dbscan, hierarchical, metrics (tự viết)
├── src/customer/                  # phần A: data_loader → explore → preprocess → clustering → evaluate → visualize
├── src/image_seg/                 # phần B: color_spaces, image_io, segment, visualize
├── scripts/                       # run_customer.py, run_image_segmentation.py
├── tests/                         # pytest cho từng module
└── reports/                       # figures/ (PNG), results/ (CSV)
```

## Cách chạy

```bash
# Toàn bộ test (74 test)
pytest tests/ -v

# Phần A: phân khúc khách hàng (mặc định scaler=standard)
python scripts/run_customer.py
python scripts/run_customer.py --data data/raw/Mall_Customers.csv --scaler minmax

# Phần B: phân đoạn ảnh
python scripts/run_image_segmentation.py --image data/images/sample.jpg --k 5
python scripts/run_image_segmentation.py --k 5 --color-space LAB --k-list 2 3 5 8
```

## Thuật toán tự viết

| Thuật toán | Code | Tài liệu |
|---|---|---|
| StandardScaler / MinMaxScaler | `src/algorithms/scalers.py` | [docs/algorithm/scaling.md](docs/algorithm/scaling.md) |
| K-means + K-means++ | `src/algorithms/kmeans.py` | [docs/algorithm/kmeans.md](docs/algorithm/kmeans.md) |
| DBSCAN | `src/algorithms/dbscan.py` | [docs/algorithm/dbscan.md](docs/algorithm/dbscan.md) |
| Agglomerative (4 linkage) + dendrogram | `src/algorithms/hierarchical.py` | [docs/algorithm/hierarchical.md](docs/algorithm/hierarchical.md) |
| Silhouette / Davies-Bouldin / inertia | `src/algorithms/metrics.py` | [docs/algorithm/metrics.md](docs/algorithm/metrics.md) |
| RGB↔HSV↔LAB + pipeline ảnh | `src/image_seg/color_spaces.py` | [docs/algorithm/image_segmentation.md](docs/algorithm/image_segmentation.md) |

Mọi lớp đều có `get_state()` / `from_state()` để lưu bằng `.npz` (không dùng pickle).

## Data đã xử lý và model đã lưu

- `data/processing/customers_processed.{csv,npz}` — đọc lại bằng `load_processed("customers_processed")`.
- `data/processing/image_sample_<RGB|HSV|LAB>.{csv,npz}` — bảng pixel (row, col, 3 kênh).
- `save_models/customer/scaler_standard.npz` và `<algo>_best.npz` (3 thuật toán); `save_models/image_seg/kmeans_k<K>_<space>.npz`.
- Nạp model: `load_model(KMeansScratch, "save_models/customer/kmeans_best.npz")`; liệt kê: `list_models()`.

## Kết quả Phần A — phân khúc khách hàng

EDA: 200 khách, không missing, không dòng trùng; outlier IQR: chỉ `annual_income` có 2 outlier (ngưỡng trên 132.75 k$).

Top 5 cấu hình theo silhouette (đủ 66 cấu hình trong `reports/results/metrics_table.csv`):

| algo | params | K | noise | silhouette | Davies-Bouldin |
|---|---|---|---|---|---|
| dbscan | eps=0.4, min_samples=8 | 3 | 145 | **0.678** | 0.462 |
| dbscan | eps=0.2, min_samples=3 | 11 | 161 | 0.646 | 0.439 |
| dbscan | eps=0.4, min_samples=5 | 6 | 98 | 0.519 | 0.780 |
| dbscan | eps=0.3, min_samples=5 | 10 | 134 | 0.514 | 0.657 |
| dbscan | eps=0.5, min_samples=8 | 5 | 92 | 0.505 | 0.631 |

Tốt nhất theo từng thuật toán (K trong 3-8): **K-means K=6** silhouette 0.427 / DB 0.828 / inertia 133.87; **Agglomerative ward K=6** silhouette 0.420; **DBSCAN** như trên.

Nhận xét: silhouette cao nhất thuộc về DBSCAN, nhưng cấu hình đó gán tới 145/200 điểm là nhiễu, nên metric chỉ được tính trên 55 điểm còn lại — không đại diện cho toàn bộ khách hàng. Trong các cấu hình **bao phủ toàn bộ 200 khách**, K-means K=6 là tốt nhất. Elbow của K-means giảm mạnh từ K=2 (inertia 389.4) xuống K=5 (168.2), K=6 (133.9) rồi chậm lại → khuỷu ở K≈5-6. Dendrogram (tự vẽ từ `dendrogram_coords`) có 2 nhánh lớn ở đỉnh, cho thấy dữ liệu có cấu trúc phân cấp rõ rệt.

Profile 6 cụm của K-means K=6 (tên gợi ý):

| cụm | số khách | tuổi TB | thu nhập TB (k$) | chi tiêu TB | % nữ | tên gợi ý |
|---|---|---|---|---|---|---|
| 0 | 38 | 26.7 | 57.6 | 47.8 | 63% | Khách trẻ, thu nhập & chi tiêu trung bình |
| 1 | 21 | 45.5 | 26.3 | 19.4 | 62% | Thu nhập thấp — chi tiêu thấp |
| 2 | 45 | 56.3 | 54.3 | 49.1 | 58% | Lớn tuổi, trung dung |
| 3 | 33 | 41.9 | 88.9 | 17.0 | 42% | Thu nhập cao — chi tiêu thấp (tiềm năng) |
| 4 | 24 | 25.3 | 25.8 | 76.9 | 58% | Trẻ, thu nhập thấp — chi tiêu cao |
| 5 | 39 | 32.7 | 86.5 | 82.1 | 54% | Thu nhập cao — chi tiêu cao (khách mục tiêu) |

![Cụm theo income-spending](reports/figures/customer/clusters_income_spending.png)
![Elbow](reports/figures/customer/elbow.png)
![Silhouette theo K](reports/figures/customer/silhouette_vs_k.png)
![Dendrogram](reports/figures/customer/dendrogram.png)
![Cụm 3D](reports/figures/customer/clusters_3d.png)

## Kết quả Phần B — phân đoạn ảnh

Ảnh `data/images/sample.jpg` được resize về 200x133 (26.600 pixel) rồi phân cụm màu bằng K-means tự viết (`init=kmeans++`, `n_init=3`).

- **Ảnh hưởng của K (RGB):** K=2 gộp toàn bộ đồi+nhà thành một cụm (inertia 108.6M); K=5 cho các vùng chính tách rõ (trời, mặt trời, đồi, nhà, khối gỗ) với inertia 15.8M; K=8 giữ được nhiều chi tiết hơn nữa (inertia 2.79M). K=5 là điểm cân bằng tốt giữa độ phẳng và chi tiết.
- **Ảnh hưởng của color space (K=5):** RGB cho kết quả đúng các vùng màu; HSV kém hơn trên ảnh này (mặt trời bị gộp sang cụm đỏ, mép horizon nhiễu) do kênh H là một góc nên khoảng cách Euclid méo — đúng như đã nêu trong tài liệu; LAB cho biên mịn, màu tự nhiên và hội tụ nhanh nhất (4 vòng so với 3 vòng RGB nhưng inertia theo thang LAB, 27 vòng với HSV).

![K=5 RGB](reports/figures/image_seg/side_by_side_k5_RGB.png)
![K=5 HSV](reports/figures/image_seg/side_by_side_k5_HSV.png)
![K=5 LAB](reports/figures/image_seg/side_by_side_k5_LAB.png)
![Lưới K=2,3,5,8 (RGB)](reports/figures/image_seg/k_grid_RGB.png)
![Palette K=5 RGB](reports/figures/image_seg/palette_k5_RGB.png)

## Ghi chú

- Chạy `grep -rniE "sklearn|scipy|skimage|cv2" src scripts tests` → không có kết quả: toàn bộ thuật toán tự viết.
- `pytest tests/ -v` → 74 passed.
