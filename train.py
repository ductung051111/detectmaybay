import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from datasets.airplane_dataset import AirplaneBBoxDataset
from models.cnn_regressor import ResNet18BBoxRegressor
from utils.metrics import iou_xywh, giou_xywh
from tqdm import tqdm


def evaluate(model, loader, device):
    model.eval()
    ious = []
    with torch.no_grad():
        for images, targets, _ in loader:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images)
            iou = iou_xywh(preds, targets)
            ious.append(iou.mean().item())
    return sum(ious) / max(1, len(ious))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train_split', type=str, required=True)
    parser.add_argument('--val_split', type=str, required=True)
    parser.add_argument('--images_root', type=str, default='.')
    parser.add_argument('--labels_root', type=str, default='.')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--image_size', type=int, default=320)
    parser.add_argument('--out_dir', type=str, default='outputs')
    parser.add_argument('--resume', type=str, default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_ds = AirplaneBBoxDataset(
        split_file=args.train_split,
        images_root=args.images_root,
        labels_root=args.labels_root,
        image_size=args.image_size,
        require_labels=True,
        augment=True,
    )
    val_ds = AirplaneBBoxDataset(
        split_file=args.val_split,
        images_root=args.images_root,
        labels_root=args.labels_root,
        image_size=args.image_size,
        require_labels=True,
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = ResNet18BBoxRegressor(pretrained=True).to(device)
    l1_criterion = nn.SmoothL1Loss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # Resume từ checkpoint nếu có
    if args.resume is not None:
        ckpt_path = Path(args.resume)
        if ckpt_path.exists():
            state = torch.load(ckpt_path, map_location=device)
            if 'model' in state:
                model.load_state_dict(state['model'])
                print(f'Resumed weights from {ckpt_path.as_posix()}')
            else:
                print(f'Checkpoint {ckpt_path.as_posix()} không hợp lệ, bỏ qua resume')

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    best_iou = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}', ncols=100)
        for images, targets, _ in pbar:
            images = images.to(device)
            targets = targets.to(device)
            preds = model(images)
            # Loss: (1 - GIoU) + lambda * SmoothL1 over xywh
            giou = giou_xywh(preds, targets)
            giou_loss = 1.0 - giou.mean()
            l1_loss = l1_criterion(preds, targets)
            loss = giou_loss + 0.1 * l1_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            pbar.set_postfix(loss=f'{loss.item():.4f}')

        avg_train_loss = running_loss / max(1, len(train_loader))
        val_iou = evaluate(model, val_loader, device)

        print(f'Epoch {epoch}: train_loss={avg_train_loss:.4f}, val_iou={val_iou:.4f}')

        # Lưu last
        torch.save({'model': model.state_dict()}, out_dir / 'last.pt')
        # Lưu best theo IoU
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save({'model': model.state_dict()}, out_dir / 'best.pt')
            print(f'New best IoU: {best_iou:.4f} -> saved to {out_dir / "best.pt"}')


if __name__ == '__main__':
    main()
