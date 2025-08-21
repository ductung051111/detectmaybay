import argparse
from pathlib import Path
from ultralytics import YOLO
import numpy as np
import cv2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images_dir', type=str, required=True, help='Thư mục ảnh nguồn')
    parser.add_argument('--labels_dir', type=str, required=True, help='Thư mục lưu nhãn YOLO')
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--device', type=str, default='cuda')
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    labels_dir = Path(args.labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO('yolov8n.pt')

    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = [p for p in images_dir.glob('*') if p.suffix.lower() in exts]

    for img_path in images:
        results = model.predict(source=str(img_path), conf=args.conf, device=args.device, verbose=False)
        if len(results) == 0:
            continue
        res = results[0]
        if res.boxes is None or res.boxes.xywhn is None:
            continue
        # Lọc class airplane nếu có trong names
        names = res.names if hasattr(res, 'names') else {}
        target_cls_ids = []
        for k, v in names.items():
            if str(v).lower() == 'airplane':
                target_cls_ids.append(int(k))
        boxes = res.boxes
        xywhn = boxes.xywhn.cpu().numpy() if hasattr(boxes, 'xywhn') else None
        cls = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes, 'cls') else None
        conf = boxes.conf.cpu().numpy() if hasattr(boxes, 'conf') else None
        if xywhn is None or cls is None or conf is None:
            continue
        idxs = np.arange(len(xywhn))
        if len(target_cls_ids) > 0:
            mask = np.isin(cls, target_cls_ids)
            idxs = idxs[mask]
        if idxs.size == 0:
            continue
        # Chọn box có conf cao nhất
        best_idx = idxs[np.argmax(conf[idxs])]
        x, y, w, h = xywhn[best_idx].tolist()
        # Viết file YOLO: class=0
        out_path = labels_dir / (img_path.stem + '.txt')
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(f'0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n')
        print(f'Labeled: {img_path.name} -> {out_path}')


if __name__ == '__main__':
    main()
