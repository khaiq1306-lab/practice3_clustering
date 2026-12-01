"""Chạy toàn bộ phần B: phân đoạn ảnh bằng K-means tự viết.

Trình tự: load ảnh -> chuyển color space + flatten -> lưu data/processing ->
K-means trên pixel với --k -> vẽ ảnh gốc/phân đoạn -> chạy nhiều K trong --k-list
-> lưu model vào save_models/image_seg -> vẽ lưới K + palette.

Chạy từ thư mục gốc project:
  python scripts/run_image_segmentation.py --image data/images/sample.jpg --k 5
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

# Thêm project root vào sys.path để import src.* khi chạy từ thư mục gốc
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.common.data_io import save_processed
from src.common.logger import get_logger
from src.common.model_io import save_model
from src.image_seg import segment, visualize
from src.image_seg.color_spaces import convert_color_space
from src.image_seg.image_io import flatten_pixels, load_image, pixels_to_dataframe

log = get_logger()

FIG_DIR = "reports/figures/image_seg"


def main() -> None:
    parser = argparse.ArgumentParser(description="Phân đoạn ảnh bằng K-means (phần B)")
    parser.add_argument("--image", default="data/images/sample.jpg")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--k-list", type=int, nargs="+", default=[2, 3, 5, 8])
    parser.add_argument("--color-space", default="RGB", choices=["RGB", "HSV", "LAB"])
    parser.add_argument("--max-size", type=int, default=200)
    args = parser.parse_args()

    space = args.color_space.upper()
    img_name = os.path.splitext(os.path.basename(args.image))[0]

    log.info("[1/5] Load và resize ảnh...")
    img = load_image(args.image, max_size=args.max_size)
    h, w = img.shape[0], img.shape[1]
    log.info(f"      {args.image} -> kích thước sau resize: {w}x{h} (N={h*w} pixel)")

    log.info(f"[2/5] Chuyển color space {space} + flatten + lưu data/processing...")
    img_conv = convert_color_space(img, space)
    pixels, shape = flatten_pixels(img_conv)
    paths = save_processed(
        f"image_{img_name}_{space}",
        arrays={"pixels": pixels, "shape": np.asarray(shape, dtype=np.int64), "img_rgb": img},
        df=pixels_to_dataframe(pixels, shape, space=space),
    )
    log.info(f"      lưu {paths['npz']} và {paths['csv']}")

    log.info(f"[3/5] Phân đoạn với K={args.k} ({space})...")
    t0 = time.time()
    res = segment.segment_image(img, args.k, color_space=space)
    dt = time.time() - t0
    log.info(f"      hội tụ sau {res['n_iter']} vòng, inertia={res['inertia']:.2f}, thời gian {dt:.2f}s")
    visualize.show_side_by_side(
        img, res["segmented"], f"Segmented (K={args.k}, {space})",
        f"{FIG_DIR}/side_by_side_k{args.k}_{space}.png",
    )

    log.info(f"[4/5] Chạy nhiều K trong {args.k_list} (segment_multiple_k) và lưu model...")
    t0 = time.time()
    results = segment.segment_multiple_k(img, args.k_list, color_space=space)
    log.info(f"      tổng thời gian {time.time() - t0:.2f}s cho {len(results)} giá trị K")
    for k, r in sorted(results.items()):
        log.info(f"      K={k}: n_iter={r['n_iter']}, inertia={r['inertia']:.2f}")
        save_model(r["model"], f"save_models/image_seg/kmeans_k{k}_{space}.npz")

    visualize.show_k_grid(img, results, f"{FIG_DIR}/k_grid_{space}.png")
    visualize.show_palette(res["centroids_rgb"], f"{FIG_DIR}/palette_k{args.k}_{space}.png")
    log.info(f"      Đã lưu biểu đồ vào {FIG_DIR}/ và model vào save_models/image_seg/")
    log.info("Xong phần B.")


if __name__ == "__main__":
    main()
