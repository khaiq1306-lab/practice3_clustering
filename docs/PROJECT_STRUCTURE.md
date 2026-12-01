# docs/PROJECT_STRUCTURE.md — Practice 3: Clustering

## Mục tiêu & ràng buộc
- Làm 2 phần trong cùng 1 project: phân khúc khách hàng + phân đoạn ảnh bằng K-means.
- **Mọi thuật toán tự viết**: K-means, DBSCAN, Agglomerative (Hierarchical), silhouette, Davies-Bouldin, StandardScaler, MinMaxScaler, chuyển color space RGB/HSV/LAB, tính toạ độ dendrogram.
- **Thư viện được dùng:** numpy, pandas, matplotlib, seaborn (chỉ để đọc file và vẽ), Pillow (chỉ để đọc/resize ảnh), pytest.
- **Cấm:** scikit-learn, scipy, scikit-image, opencv cho bất kỳ thuật toán nào.
- Mỗi thuật toán có file mô tả trong `docs/algorithm/` viết **trước**, code bám theo mô tả.

## Cấu trúc thư mục
```
practice3_clustering/
├── README.md                        # hướng dẫn chạy, kết quả, nhận xét
├── requirements.txt                 # thư viện được dùng (không có sklearn/scipy)
├── docs/
│   ├── PROJECT_STRUCTURE.md         # đặc tả dự án (file này)
│   └── algorithm/                   # mô tả thuật toán (ý tưởng, công thức, pseudo-code)
│       ├── scaling.md               # StandardScaler, MinMaxScaler
│       ├── kmeans.md                # K-means, K-means++
│       ├── dbscan.md                # DBSCAN
│       ├── hierarchical.md          # Agglomerative: single/complete/average/ward, dendrogram
│       ├── metrics.md               # silhouette, Davies-Bouldin, inertia/elbow
│       └── image_segmentation.md    # pipeline phân đoạn ảnh, color space
├── data/
│   ├── raw/
│   │   └── Mall_Customers.csv       # dataset gốc (Kaggle)
│   ├── images/
│   │   └── sample.jpg               # ảnh cho phần B
│   └── processing/                  # data sau xử lý: .csv để xem, .npz để module khác đọc
│       ├── customers_processed.csv
│       ├── customers_processed.npz
│       ├── image_<tên>_<space>.csv
│       └── image_<tên>_<space>.npz
├── save_models/                     # model sau khi train (.npz)
│   ├── customer/                    # scaler_*.npz, kmeans_best.npz, dbscan_best.npz, agglomerative_best.npz
│   └── image_seg/                   # kmeans_k<K>_<space>.npz
├── src/
│   ├── __init__.py
│   ├── common/
│   │   ├── __init__.py
│   │   ├── data_io.py               # lưu/đọc data đã xử lý (.csv + .npz) vào data/processing/
│   │   └── model_io.py              # lưu/đọc model vào save_models/ (.npz)
│   ├── algorithms/                  # thuật toán tự viết, dùng chung cho A và B
│   │   ├── __init__.py
│   │   ├── scalers.py               # StandardScalerScratch, MinMaxScalerScratch
│   │   ├── kmeans.py                # KMeansScratch, euclidean_distances
│   │   ├── dbscan.py                # DBSCANScratch
│   │   ├── hierarchical.py          # AgglomerativeScratch, dendrogram_coords
│   │   └── metrics.py               # silhouette, Davies-Bouldin, inertia
│   ├── customer/
│   │   ├── __init__.py
│   │   ├── data_loader.py           # đọc CSV, chuẩn hóa tên cột
│   │   ├── explore.py               # missing, outliers, phân phối, scatter
│   │   ├── preprocess.py            # làm sạch, mã hóa gender, scale
│   │   ├── clustering.py            # chạy 3 thuật toán qua lưới tham số
│   │   ├── evaluate.py              # bảng metric, elbow, chọn mô hình tốt nhất
│   │   └── visualize.py             # elbow, silhouette, scatter cụm, dendrogram
│   └── image_seg/
│       ├── __init__.py
│       ├── color_spaces.py          # RGB <-> HSV, RGB <-> LAB (tự cài)
│       ├── image_io.py              # load, resize, flatten, unflatten, xuất DataFrame pixel
│       ├── segment.py               # K-means trên pixel, thay bằng centroid, reshape
│       └── visualize.py             # ảnh gốc vs ảnh phân đoạn
├── scripts/
│   ├── run_customer.py              # chạy toàn bộ phần A
│   └── run_image_segmentation.py    # chạy toàn bộ phần B
├── tests/
│   ├── test_io.py                   # data_io + model_io
│   ├── test_scalers.py
│   ├── test_kmeans.py
│   ├── test_dbscan.py
│   ├── test_hierarchical.py
│   ├── test_metrics.py
│   └── test_color_spaces.py
└── reports/
    ├── figures/                     # biểu đồ PNG
    └── results/                     # CSV kết quả (bảng metric, nhãn cụm)
```

## Luồng dữ liệu
- Phần A: `data/raw/Mall_Customers.csv` → data_loader → explore → preprocess (scalers) → **lưu `data/processing/customers_processed.{csv,npz}`** → clustering (kmeans/dbscan/hierarchical) → evaluate (metrics) → visualize → **lưu `save_models/customer/*.npz`** → `reports/`
- Phần B: `data/images/sample.jpg` → image_io + color_spaces → **lưu `data/processing/image_<tên>_<space>.{csv,npz}`** → segment (kmeans) → **lưu `save_models/image_seg/*.npz`** → visualize → `reports/figures/`

## Quy ước chung cho model và data
- Mọi lớp thuật toán có `get_state() -> dict` và `@classmethod from_state(state) -> obj`. Giá trị trong dict là np.ndarray, int, float, str hoặc bool. Khóa có giá trị None bị bỏ qua khi lưu; `from_state` dùng `state.get(key)`.
- `.npz` luôn lưu bằng `np.savez_compressed`, đọc với `allow_pickle=False`.

## Thứ tự dựng
1. Khung dự án → 2. `data_io.py` → 3. `model_io.py` → 4. `test_io.py`
5-19. Từng thuật toán theo bộ ba **mô tả (docs) → code → test**: scaling, kmeans, dbscan, hierarchical, metrics
20-26. Phần A: data_loader → explore → preprocess → clustering → evaluate → visualize → run_customer
27-33. Phần B: image_segmentation.md → color_spaces → test_color_spaces → image_io → segment → visualize → run_image_segmentation
34. Kiểm tra end-to-end → 35. README

## Lưu ý / giả định cần xác nhận
- Mình hiểu "folder algorithm mô tả thuật toán" là **tài liệu**, nằm trong `docs/algorithm/`; còn **code** thuật toán nằm ở `src/algorithms/`. (Đã sửa chính tả `algorthm` thành `algorithm`.)
- Thuật toán thực hiện: K-means, DBSCAN, Agglomerative. K-medoids không làm (đề chỉ nêu "e.g.").
- Dataset: Mall Customers (Kaggle), cột `CustomerID, Genre, Age, Annual Income (k$), Spending Score (1-100)`.
- Gender chỉ để phân tích, không đưa vào phân cụm.
- Seaborn dùng vẽ không KDE (vì KDE của seaborn cần scipy).

---
