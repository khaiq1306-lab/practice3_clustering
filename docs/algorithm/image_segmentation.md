# Phân đoạn ảnh bằng K-means — code ở `src/image_seg/`

## 1. Mục tiêu

Biến ảnh thành K vùng màu phẳng (posterize): mỗi pixel được thay bằng màu trung bình (centroid) của cụm mà nó thuộc về, dùng `KMeansScratch` tự viết.

## 2. Input / Output

- **Input:** ảnh RGB uint8 (H, W, 3), tham số `k`, `color_space` ∈ {RGB, HSV, LAB}.
- **Output:** `segmented` (H, W, 3) uint8 ảnh phân đoạn, `labels` (H, W), `centroids_rgb` (K, 3), `inertia`, `n_iter`, `model` (lưu được .npz).
- **Pipeline:** resize (PIL, LANCZOS, cạnh dài = `max_size`) → chuyển color space (tự cài) → flatten thành (N = h·w, 3) → K-means (kmeans++, n_init=3) → thay mỗi pixel bằng centroid cụm → reshape (h, w, 3) → chuyển ngược về RGB, clip 0–255.

## 3. Evaluation metric

- **Inertia theo K** (RGB): K=2 → 108.6M, K=5 → 15.8M, K=8 → 2.79M → chọn K tại điểm gãy, **K=5 cân bằng** giữa chi tiết và độ phẳng.
- **So sánh color space:** LAB cho biên mịn, tự nhiên và hội tụ nhanh nhất; HSV kém hơn vì kênh H là một góc — khoảng cách Euclid méo (H=1 và H=254 gần nhau trên vòng tròn nhưng cách xa trên đường thẳng).

## 4. How it works

- **RGB↔HSV** (đưa cả 3 kênh về thang 0–255 khi cluster): V = Cmax, S = Δ/Cmax (Δ = Cmax−Cmin), H = 60°·(((G−B)/Δ) mod 6) nếu Cmax=R (tương tự cho G, B; Δ=0 thì H=0). Ngược lại: h = H/255·360, C = V·S, X = C·(1−|(h/60 mod 2)−1|), m = V−C, chọn bộ (R′,G′,B′) theo khoảng của h rồi cộng m.
- **RGB↔LAB** (perceptually uniform hơn): sRGB → linear (c ≤ 0.04045 thì c/12.92, ngược lại ((c+0.055)/1.055)^2.4) → XYZ bằng ma trận D65 → chia điểm trắng D65 (Xn=0.95047, Yn=1, Zn=1.08883) → f(t) = t^⅓ nếu t > (6/29)³, ngược lại t/(3(6/29)²)+4/29 → L = 116f(Y/Yn)−16, a = 500(f(X/Xn)−f(Y/Yn)), b = 200(f(Y/Yn)−f(Z/Zn)). Ngược lại bằng các bước đảo + gamma, clip [0, 255].
- **Vì phải resize:** K-means tốn O(N·K·D), ảnh 480×320 = 153.600 pixel quá chậm; resize cạnh dài 200 → N ≈ 26.600, chạy nhanh mà thị giác vẫn rõ.

## 5. Data used

- `data/images/sample.jpg`, resize 200×133 = **26.600 pixel**; chạy K ∈ {2, 3, 5, 8} × 3 color space.
- Lưu pixel vào `data/processing/image_sample_<space>.{csv,npz}`, model vào `save_models/image_seg/kmeans_k<K>_<space>.npz`, ảnh kết quả ở `reports/figures/image_seg/`.
