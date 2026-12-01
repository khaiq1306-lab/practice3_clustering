# K-means & K-means++ — code ở `src/algorithms/kmeans.py`

## 1. Mục tiêu

Chia N điểm dữ liệu thành K cụm sao cho **inertia** (tổng bình phương khoảng cách từ mỗi điểm tới tâm cụm của nó) nhỏ nhất.

## 2. Input / Output

- **Input:** `X` mảng (N, D) float64; tham số `n_clusters, init, n_init, max_iters, tol, random_state`.
- **Output:** `centroids_` (K, D), `labels_` (N,), `inertia_`, `n_iter_`, `inertia_history_`; `predict(X_new)` gán cụm cho điểm mới theo centroid gần nhất. Lưu/nạp được bằng `get_state()/from_state()` (.npz).

## 3. Evaluation metric

- **Inertia (WCSS):** `J = Σ ||x_i − c_label(i)||²` — vừa là hàm mục tiêu vừa để vẽ **elbow** chọn K.
- So sánh giữa các K bằng **silhouette / Davies-Bouldin** (xem `metrics.md`).

## 4. How it works

1. Khởi tạo K centroid: `random`, hoặc `kmeans++` (centroid sau chọn với xác suất tỉ lệ **D²**, D = khoảng cách tới centroid gần nhất đã chọn → cụm xa được ưu tiên làm tâm).
2. Lặp tối đa `max_iters` vòng: gán nhãn theo argmin khoảng cách Euclid (ma trận N×K tính bằng `||x||² − 2x·c + ||c||²`, không vòng for qua từng điểm) → cập nhật centroid = trung bình các điểm trong cụm → **cụm rỗng thì gán lại 1 điểm ngẫu nhiên** → dừng khi độ dịch chuyển lớn nhất của centroid < `tol`.
3. Chạy `n_init` lần với seed khác nhau, giữ lần có inertia thấp nhất. Mỗi vòng J không tăng → thuật toán hội tụ. Độ phức tạp **O(N·K·D)/vòng**.

Nhược điểm: cần biết trước K, giả định cụm dạng cầu, nhạy outlier và khởi tạo (khắc phục bằng kmeans++ + n_init).

## 5. Data used

- **Phần A:** X khách hàng đã scale, shape (200, 3), chạy K = 2..10.
- **Phần B:** mỗi pixel là 1 vector màu (26.600, 3) → bắt buộc kmeans++ + vectorized để chạy kịp.
