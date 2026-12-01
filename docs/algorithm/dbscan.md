# DBSCAN — code ở `src/algorithms/dbscan.py`

## 1. Mục tiêu

Gom cụm theo **mật độ**: các điểm dày đặc trong một vùng thành một cụm; điểm nằm thưa (noise) gán nhãn **-1**. Không cần biết trước số cụm K, cụm có hình dạng tùy ý (không nhất thiết hình cầu như K-means).

## 2. Input / Output

- **Input:** `X` (N, D); tham số `eps` (bán kính lân cận), `min_samples`.
- **Output:** `labels_` (N,) với -1 = noise, `core_points_`, `core_labels_`, `n_clusters_`, `n_noise_`; `predict(X_new)` gán theo core point gần nhất nếu khoảng cách ≤ eps, ngược lại -1.

## 3. Evaluation metric

- Silhouette / Davies-Bouldin phải **bỏ các điểm -1** khi tính (noise không thuộc cụm nào).
- Chọn cấu hình: silhouette cao + số cụm hợp lý (3–8) + ít noise. Chọn `eps` theo đồ thị **k-distance**: khoảng cách tới lân cận thứ k gần nhất, lấy điểm khuỷu tay.

## 4. How it works

- `N_ε(p) = {q : ||p−q|| ≤ ε}` **bao gồm chính p**. Điểm là **core** nếu `|N_ε(p)| ≥ min_samples`; **border** nếu không phải core nhưng nằm trong N_ε của một core; còn lại là noise.
- Duyệt từng điểm chưa thăm: nếu là core → tạo cụm mới và mở rộng bằng **BFS hàng đợi** (`deque`, không đệ quy để tránh tràn stack); nếu không phải core → tạm gán -1, về sau có thể thành border của cụm khác. Border point thuộc **cụm được duyệt trước**.
- Độ phức tạp **O(N²)** (ma trận khoảng cách đầy đủ) — chấp nhận được với N ≈ 200.

Nhược: nhạy với eps/min_samples; kém khi mật độ các cụm không đều.

## 5. Data used

- X khách hàng đã scale (200, 3); lưới `eps` 0.2–0.8 bước 0.1 × `min_samples` {3, 5, 8} = 21 cấu hình.
