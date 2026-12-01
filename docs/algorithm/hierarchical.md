# Agglomerative (Hierarchical) + Dendrogram — code ở `src/algorithms/hierarchical.py`

## 1. Mục tiêu

Bottom-up: bắt đầu với N cụm (mỗi cụm 1 điểm), mỗi bước gộp **2 cụm gần nhất** theo một quy tắc linkage → thu được cây phân cấp (dendrogram), cắt ở mọi mức để lấy số cụm K bất kỳ.

## 2. Input / Output

- **Input:** `X` (N, D); `n_clusters`, `linkage` ∈ {single, complete, average, ward}.
- **Output:** `linkage_matrix_` Z shape (N−1, 4), mỗi dòng `[id1, id2, distance, size]`; `labels_` từ `cut_tree(Z, K)`; `cluster_centers_`; `predict(X_new)` gán theo tâm cụm gần nhất. Hàm `dendrogram_coords(Z)` tự tính toạ độ vẽ dendrogram (không cần scipy).

## 3. Evaluation metric

- So sánh các cặp (linkage, K) bằng **silhouette / Davies-Bouldin**.
- Dendrogram dùng để **nhìn trực quan** cấu trúc phân cấp của dữ liệu (chọn K chỗ cắt cao).

## 4. How it works

- Mỗi bước: tìm cặp cụm đang hoạt động có khoảng cách nhỏ nhất → ghi 1 dòng vào Z (cụm mới có id = N + step) → cập nhật khoảng cách từ cụm mới tới các cụm còn lại theo **Lance-Williams**:
  - `single`: min; `complete`: max; `average`: trung bình có trọng số theo size;
  - `ward`: làm việc trên **bình phương khoảng cách**: `d²(A∪B,C) = [(|A|+|C|)·d²(A,C) + (|B|+|C|)·d²(B,C) − |C|·d²(A,B)] / (|A|+|B|+|C|)`; distance ghi vào Z là **sqrt** để cùng đơn vị Euclid.
- `cut_tree(Z, K)`: thực hiện N−K lần gộp đầu bằng union-find; nhãn 0..K−1 đánh theo thứ tự xuất hiện của điểm.
- Dendrogram: thứ tự lá tính đệ quy, x của cụm cha = trung bình 2 con, vẽ với `x_vẽ = 10·x + 5`; mỗi lần gộp vẽ một chữ U ngược `icoord=[x1,x1,x2,x2]`, `dcoord=[d_con1, dist, dist, d_con2]`.
- Độ phức tạp **O(N³)** — ổn với N = 200. Ưu: tất định, không cần biết K trước. Nhược: gộp là vĩnh viễn (không hoàn tác), predict phải gán theo tâm cụm.

## 5. Data used

- X khách hàng đã scale (200, 3); chạy 4 linkage × K = 2..10 = 36 cấu hình, nhưng chỉ fit 1 lần mỗi linkage rồi `cut_tree` theo K để tiết kiệm thời gian.
