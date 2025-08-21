### Bài toán: Detect máy bay bằng CNN regression (tọa độ bbox)

Các bước thực hiện (đã có sẵn script):

1. Chuẩn bị môi trường

- Cài dependencies:

```
pip install -r requirements.txt
```

2. Tạo train/test split (ngẫu nhiên 200 ảnh cho test)

```
python tools/split_dataset.py \
  --images_dir airplanes/airplanes \
  --out_dir splits \
  --test_count 200 \
  --seed 42
```

3. Tạo nhãn (label) bbox

- Cách A: Tự gán nhãn (Labelme, CVAT, Roboflow, v.v.), sau đó chuyển về định dạng YOLO (1 object/ảnh: airplane).
- Cách B (tùy chọn): Auto-label bằng YOLO COCO pretrained:

```
python tools/autolabel_yolo.py \
  --images_dir airplanes/airplanes \
  --labels_dir labels/airplanes \
  --conf 0.25
```

Script sẽ lưu nhãn YOLO `.txt` tương ứng mỗi ảnh (class 0 là airplane).

4. Train model CNN regression trả về bbox (x_center, y_center, w, h) dạng normalized [0,1]

```
python train.py \
  --train_split splits/train.txt \
  --val_split splits/test.txt \
  --images_root . \
  --labels_root . \
  --epochs 30 \
  --batch_size 16 \
  --lr 1e-3 \
  --out_dir outputs
```

5. Infer trên bộ test và xuất kết quả

```
python infer.py \
  --checkpoint outputs/best.pt \
  --split splits/test.txt \
  --images_root . \
  --out_csv outputs/predictions.csv \
  --vis_dir outputs/vis
```

Kết quả: CSV chứa bbox dự đoán cho từng ảnh, và ảnh vẽ bbox trong `outputs/vis/`.

Thư mục/định dạng dữ liệu mong đợi:

- Ảnh: `airplanes/airplanes/*.jpg`
- Nhãn YOLO: `labels/airplanes/<same_name>.txt` với mỗi dòng: `0 x y w h` (normalized theo W,H).
- Split: `splits/train.txt`, `splits/test.txt` (mỗi dòng là đường dẫn ảnh tương đối root).

Ghi chú

- Model dùng backbone ResNet18, head regression 4 chiều (sigmoid). Loss: SmoothL1. Metric: IoU.
- Không dùng augmentation hình học để đơn giản hóa (không cần biến đổi bbox). Bạn có thể bổ sung sau.
