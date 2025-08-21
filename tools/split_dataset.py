import argparse
import random
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--images_dir', type=str, required=True, help='Thư mục chứa ảnh đầu vào')
    parser.add_argument('--out_dir', type=str, default='splits', help='Thư mục lưu file split')
    parser.add_argument('--test_count', type=int, default=200, help='Số ảnh test')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    images_dir = Path(args.images_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = [p for p in images_dir.glob('*') if p.suffix.lower() in exts]
    images = sorted(images)
    if len(images) == 0:
        raise FileNotFoundError(f'Không tìm thấy ảnh trong {images_dir}')

    random.seed(args.seed)
    indices = list(range(len(images)))
    random.shuffle(indices)

    test_count = min(args.test_count, len(images))
    test_idx = set(indices[:test_count])

    train_list = []
    test_list = []

    # Lưu đường dẫn tương đối theo root dự án
    project_root = Path.cwd()

    for i, p in enumerate(images):
        rel = p.relative_to(project_root) if p.is_absolute() else p
        rel_posix = rel.as_posix()
        if i in test_idx:
            test_list.append(rel_posix)
        else:
            train_list.append(rel_posix)

    (out_dir / 'train.txt').write_text('\n'.join(train_list), encoding='utf-8')
    (out_dir / 'test.txt').write_text('\n'.join(test_list), encoding='utf-8')

    print(f'Train: {len(train_list)} ảnh, Test: {len(test_list)} ảnh')
    print(f'Đã lưu: {out_dir / "train.txt"} và {out_dir / "test.txt"}')


if __name__ == '__main__':
    main()
