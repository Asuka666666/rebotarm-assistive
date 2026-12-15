"""Generate a printable 300-DPI A4 sheet of tabletop ArUco markers and its JSON layout."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .aruco_table_calibration import ARUCO_DICTIONARIES, ArucoTableLayout

DPI = 300
MM_PER_INCH = 25.4
A4_WIDTH_MM = 210.0
A4_HEIGHT_MM = 297.0


def _mm_to_px(mm: float) -> int:
    return int(round(mm * DPI / MM_PER_INCH))


def render_aruco_sheet(layout: ArucoTableLayout) -> np.ndarray:
    """Render an A4 300-DPI printable sheet with cut boxes, +X arrows and target coordinates."""
    width = _mm_to_px(A4_WIDTH_MM)
    height = _mm_to_px(A4_HEIGHT_MM)
    sheet = np.full((height, width, 3), 255, dtype=np.uint8)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARIES[layout.dictionary])

    title = f"reBot Arm Tabletop ArUco Markers ({layout.dictionary}) - Print at 100% Scale (No Fit-to-Page)"
    cv2.putText(sheet, title, (_mm_to_px(12), _mm_to_px(16)), cv2.FONT_HERSHEY_SIMPLEX,
                1.05, (20, 20, 20), 2, cv2.LINE_AA)
    subtitle = "Cut along dashed border. Align center cross with base_link XY; point TOP arrow toward +X (away from arm base)."
    cv2.putText(sheet, subtitle, (_mm_to_px(12), _mm_to_px(24)), cv2.FONT_HERSHEY_SIMPLEX,
                0.72, (60, 60, 60), 2, cv2.LINE_AA)

    cols = 2
    cell_w = _mm_to_px(90.0)
    cell_h = _mm_to_px(105.0)
    origin_x = _mm_to_px(15.0)
    origin_y = _mm_to_px(36.0)

    for idx, spec in enumerate(layout.markers):
        row, col = divmod(idx, cols)
        cx = origin_x + col * cell_w + cell_w // 2
        cy = origin_y + row * cell_h + cell_h // 2

        marker_px = _mm_to_px(spec.size_m * 1000.0)
        marker_img = cv2.aruco.generateImageMarker(dictionary, spec.marker_id, marker_px)
        marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

        x0 = cx - marker_px // 2
        y0 = cy - marker_px // 2
        sheet[y0:y0 + marker_px, x0:x0 + marker_px] = marker_bgr

        # Quiet zone border (12 mm margin around the black square)
        pad = _mm_to_px(12.0)
        cv2.rectangle(sheet, (x0 - pad, y0 - pad - _mm_to_px(8)),
                      (x0 + marker_px + pad, y0 + marker_px + pad + _mm_to_px(10)),
                      (160, 160, 160), 2)

        # +X forward arrow above the marker
        arrow_y2 = y0 - _mm_to_px(10)
        arrow_y1 = y0 - _mm_to_px(2)
        cv2.arrowedLine(sheet, (cx, arrow_y1), (cx, arrow_y2), (20, 20, 20), 3, tipLength=0.35)
        cv2.putText(sheet, "+X (Forward)", (cx + _mm_to_px(4), arrow_y1 - _mm_to_px(2)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72, (20, 20, 20), 2, cv2.LINE_AA)

        # Edge center tick marks to help align marker center with table ruler marks
        tick = _mm_to_px(5.0)
        cv2.line(sheet, (x0 - pad, cy), (x0 - pad + tick, cy), (40, 40, 220), 2)
        cv2.line(sheet, (x0 + marker_px + pad - tick, cy), (x0 + marker_px + pad, cy), (40, 40, 220), 2)
        cv2.line(sheet, (cx, y0 + marker_px + pad - tick), (cx, y0 + marker_px + pad), (40, 40, 220), 2)

        label = f"ID {spec.marker_id} | size={spec.size_m * 1000:.0f}mm | XY=({spec.center_xy_m[0]:+.3f}, {spec.center_xy_m[1]:+.3f})m"
        cv2.putText(sheet, label, (x0 - pad + _mm_to_px(2), y0 + marker_px + pad + _mm_to_px(6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 20), 2, cv2.LINE_AA)

    # 100 mm verification ruler at bottom
    ry = height - _mm_to_px(18)
    rx0 = _mm_to_px(15)
    rx1 = rx0 + _mm_to_px(100.0)
    cv2.line(sheet, (rx0, ry), (rx1, ry), (0, 0, 0), 3)
    for mm in range(0, 101, 10):
        tx = rx0 + _mm_to_px(mm)
        th = _mm_to_px(4 if mm % 50 == 0 else 2.5)
        cv2.line(sheet, (tx, ry - th), (tx, ry + th), (0, 0, 0), 2)
    cv2.putText(sheet, "Scale Check: 100 mm (measure with ruler after printing!)",
                (rx1 + _mm_to_px(5), ry + _mm_to_px(2)), cv2.FONT_HERSHEY_SIMPLEX,
                0.72, (0, 0, 0), 2, cv2.LINE_AA)
    return sheet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size-mm", type=float, default=40.0, help="ArUco black square side length in mm (default: 40)")
    parser.add_argument("--table-z-m", type=float, default=0.0, help="Table Z height in base_link metres (default: 0.0)")
    parser.add_argument("--layout-in", type=Path, help="Optional existing ArUco layout JSON to render")
    parser.add_argument("--image-out", type=Path, default=Path("build/aruco_table_markers_a4_300dpi.png"))
    parser.add_argument("--layout-out", type=Path, default=Path("build/aruco_table_layout.json"))
    args = parser.parse_args()

    if args.layout_in:
        layout = ArucoTableLayout.load(args.layout_in)
    else:
        layout = ArucoTableLayout.default(size_m=args.size_mm / 1000.0, table_z_m=args.table_z_m)

    args.image_out.parent.mkdir(parents=True, exist_ok=True)
    args.layout_out.parent.mkdir(parents=True, exist_ok=True)
    sheet = render_aruco_sheet(layout)
    cv2.imwrite(str(args.image_out), sheet)
    args.layout_out.write_text(json.dumps(layout.as_dict(), indent=2) + "\n", encoding="utf-8")
    print(f"Saved printable A4 sheet: {args.image_out}")
    print(f"Saved ArUco layout JSON:  {args.layout_out}")


if __name__ == "__main__":
    main()
