# Evaluation metrics — code ở `src/algorithms/metrics.py`

## 1. Mục tiêu

Chấm điểm chất lượng phân cụm **không cần ground truth**, dùng để so sánh 66 cấu hình (3 thuật toán × lưới tham số) và chọn model tốt nhất.

## 2. Input / Output

- **Input:** `X` (N, D), `labels` (N,) — nhãn -1 là noise của DBSCAN.
- **Output:** `silhouette_score(X, labels)` (float, càng cao càng tốt, trong [−1, 1]); `davies_bouldin_score(...)` (float, càng thấp càng tốt); `inertia_score(...)`; `silhouette_samples(...)` trả mảng s(i) từng điểm, điểm noise = NaN.

## 3. Evaluation metric

Chính là 3 metric ở trên, với quy tắc đọc:

- silhouette **cao** + Davies-Bouldin **thấp** = cụm gọn và cách xa nhau;
- cần **≥ 2 cụm** (sau khi bỏ noise), nếu không thì ValueError vì metric vô nghĩa;
- điểm noise (-1) **bị loại** khi tính (`ignore_noise=True`).

## 4. How it works

- **Silhouette từng điểm:** `a(i)` = khoảng cách TB từ i tới các điểm cùng cụm (cụm chỉ có 1 điểm thì quy ước s = 0); `b(i)` = min trong các khoảng cách TB tới một cụm khác; `s(i) = (b−a)/max(a,b)`; score = trung bình s(i). Tốn O(N²) (ma trận khoảng cách N×N) nên có `sample_size` để tính trên mẫu ngẫu nhiên khi N lớn.
- **Davies-Bouldin:** `S_i` = khoảng cách TB từ các điểm của cụm i tới tâm cụm; `M_ij` = khoảng cách giữa 2 tâm; `DB = (1/K)·Σ_i max_{j≠i} (S_i+S_j)/M_ij`.
- **Inertia/elbow:** inertia = WCSS = hàm mục tiêu của K-means; vẽ theo K, chọn K tại **khuỷu tay** (tăng K thêm không giảm inertia nhiều nữa).

## 5. Data used

- X đã scale của 200 khách hàng, tính cho toàn bộ 66 cấu hình và lưu vào `reports/results/metrics_table.csv`; chọn best trong khoảng K = 3..8 (`evaluate.select_best`).
