import argparse
import csv
from pathlib import Path
import torch
import cv2
import numpy as np
from models.cnn_regressor import ResNet18BBoxRegressor
from utils.box import xywh_norm_to_xyxy_pixel
from utils.visualize import draw_box_and_save


def enhance_image(image_rgb):
    """Cải thiện ảnh để detect máy bay tốt hơn"""
    # Chuyển sang LAB để cải thiện contrast
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Cải thiện contrast cho channel L (lightness)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    l = clahe.apply(l)
    
    # Merge lại và chuyển về RGB
    enhanced_lab = cv2.merge([l, a, b])
    enhanced_rgb = cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2RGB)
    
    return enhanced_rgb


def debug_bbox(x, y, w, h, orig_width, orig_height, img_name):
    """Debug bounding box coordinates"""
    print(f"\n=== Debug {img_name} ===")
    print(f"Normalized: x={x:.4f}, y={y:.4f}, w={w:.4f}, h={h:.4f}")
    
    # Cách 1: Dùng hàm hiện tại
    x1, y1, x2, y2 = xywh_norm_to_xyxy_pixel(x, y, w, h, orig_width, orig_height)
    print(f"Method 1 - xywh_norm_to_xyxy: ({x1}, {y1}, {x2}, {y2})")
    
    # Cách 2: Convert trực tiếp
    x_center = x * orig_width
    y_center = y * orig_height
    w_pixel = w * orig_width
    h_pixel = h * orig_height
    
    x1_direct = int(x_center - w_pixel/2)
    y1_direct = int(y_center - h_pixel/2)
    x2_direct = int(x_center + w_pixel/2)
    y2_direct = int(y_center + h_pixel/2)
    
    print(f"Method 2 - Direct: ({x1_direct}, {y1_direct}, {x2_direct}, {y2_direct})")
    print(f"Image size: {orig_width}x{orig_height}")
    
    return (x1, y1, x2, y2), (x1_direct, y1_direct, x2_direct, y2_direct)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--split', type=str, required=True)
    parser.add_argument('--images_root', type=str, default='.')
    parser.add_argument('--image_size', type=int, default=320)
    parser.add_argument('--out_csv', type=str, default='outputs/predictions.csv')
    parser.add_argument('--vis_dir', type=str, default=None)
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    with open(args.split, 'r', encoding='utf-8') as f:
        image_rel_paths = [line.strip() for line in f if line.strip()]

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    model = ResNet18BBoxRegressor(pretrained=False).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state['model'])
    model.eval()

    out_csv_path = Path(args.out_csv)
    out_csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['image_path', 'x', 'y', 'w', 'h'])
        for rel in image_rel_paths:
            img_path = Path(args.images_root) / Path(rel)
            image_bgr = cv2.imread(str(img_path))
            if image_bgr is None:
                raise FileNotFoundError(f'Không đọc được ảnh: {img_path}')
            orig_height, orig_width = image_bgr.shape[:2]
            image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            
            # Cải thiện ảnh trước khi predict
            image_rgb = enhance_image(image_rgb)
            
            # Dùng INTER_CUBIC để giữ chi tiết tốt hơn
            resized = cv2.resize(image_rgb, (args.image_size, args.image_size), 
                               interpolation=cv2.INTER_CUBIC)
            tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
            mean_t = torch.tensor(mean, dtype=tensor.dtype).view(3, 1, 1)
            std_t = torch.tensor(std, dtype=tensor.dtype).view(3, 1, 1)
            tensor = ((tensor - mean_t) / std_t).unsqueeze(0).to(device)
            with torch.no_grad():
                pred = model(tensor)[0].cpu().numpy().tolist()  # [x,y,w,h]
            writer.writerow([img_path.as_posix()] + [f'{v:.6f}' for v in pred])

            if args.vis_dir is not None:
                x, y, w, h = pred
                
                if args.debug:
                    bbox1, bbox2 = debug_bbox(x, y, w, h, orig_width, orig_height, Path(rel).name)
                    # Dùng method 2 (direct) để test
                    xyxy = bbox2
                else:
                    # Model predicts normalized coordinates, convert directly to pixel coordinates
                    xyxy = xywh_norm_to_xyxy_pixel(x, y, w, h, orig_width, orig_height)
                
                out_img = Path(args.vis_dir) / Path(rel).name
                draw_box_and_save(img_path.as_posix(), xyxy, out_img.as_posix())
                
    print(f'Đã lưu dự đoán: {out_csv_path}')


if __name__ == '__main__':
    main()
