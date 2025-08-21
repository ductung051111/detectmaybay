import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split_file', type=str, required=True, help='Đường dẫn split gốc (train/test)')
    parser.add_argument('--labels_root', type=str, default='.', help='Root chứa thư mục labels')
    parser.add_argument('--out_file', type=str, default=None, help='File đầu ra; nếu không có sẽ ghi đè file gốc')
    args = parser.parse_args()

    split_path = Path(args.split_file)
    labels_root = Path(args.labels_root)
    out_path = Path(args.out_file) if args.out_file else split_path

    if not split_path.exists():
        raise FileNotFoundError(f'Không thấy split_file: {split_path}')

    lines = [line.strip() for line in split_path.read_text(encoding='utf-8').splitlines() if line.strip()]

    kept = []
    dropped = []
    for rel in lines:
        img_path = Path(rel)
        label_path = labels_root / 'labels' / 'airplanes' / f'{img_path.stem}.txt'
        if label_path.exists():
            kept.append(rel)
        else:
            dropped.append(rel)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text('\n'.join(kept), encoding='utf-8')

    print(f'Input: {split_path} -> {len(lines)} ảnh')
    print(f'Kept: {len(kept)} ảnh, Dropped (missing labels): {len(dropped)} ảnh')
    if dropped:
        print('Ví dụ thiếu:', dropped[:10])


if __name__ == '__main__':
    main()

