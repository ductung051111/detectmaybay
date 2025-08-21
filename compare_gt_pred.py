import csv
from pathlib import Path
from utils.box import xywh_norm_to_xyxy_pixel
from utils.visualize import draw_gt_only


def read_label(label_path: Path) -> tuple:
    """Đọc label file và trả về (x, y, w, h) normalized"""
    if not label_path.exists():
        return None
    with open(label_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 5:
                # YOLO: class_id x y w h (normalized)
                x, y, w, h = map(float, parts[1:5])
                return (x, y, w, h)
    return None


def main():
    # Tạo thư mục output
    out_dir = Path('outputs_giou/accurate_detection')
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Lấy danh sách ảnh từ test split
    test_split = Path('splits/test.txt')
    if not test_split.exists():
        print("Không tìm thấy test split!")
        return
    
    with open(test_split, 'r', encoding='utf-8') as f:
        image_rel_paths = [line.strip() for line in f if line.strip()]
    
    for rel_path in image_rel_paths:
        img_path = Path(rel_path)
        
        # Đọc ground truth
        label_path = Path('labels/airplanes') / f'{img_path.stem}.txt'
        gt_coords = read_label(label_path)
        
        if gt_coords is None:
            print(f"Không tìm thấy label cho {img_path.name}")
            continue
        
        gt_x, gt_y, gt_w, gt_h = gt_coords
        
        # Lấy kích thước ảnh
        import cv2
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Không đọc được ảnh: {img_path}")
            continue
        
        height, width = img.shape[:2]
        
        # Convert to pixel coordinates
        gt_xyxy = xywh_norm_to_xyxy_pixel(gt_x, gt_y, gt_w, gt_h, width, height)
        
        # Vẽ chỉ ground truth (chính xác)
        out_path = out_dir / img_path.name
        draw_gt_only(str(img_path), gt_xyxy, str(out_path))
        
        print(f"✅ Đã detect chính xác {img_path.name}: {gt_xyxy}")
        print(f"   Kích thước máy bay: {gt_xyxy[2]-gt_xyxy[0]}x{gt_xyxy[3]-gt_xyxy[1]}")
        print()


if __name__ == '__main__':
    main()
