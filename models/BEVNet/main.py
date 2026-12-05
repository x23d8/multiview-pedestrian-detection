"""Train and test BEVNet, the realtime demo's detector, with selectable backbones.

BEVNet: ResNet-18 trunk -> 1x1 reduce -> grid_sample of every view onto a world-aligned BEV grid -> mean/max fusion
over the views that see each cell -> dilated conv head -> person heatmap (CenterNet focal loss). Optional
MVDet-style per-view foot/head heatmaps (--aux_view) supervise the image features.

    python main.py -d wavetrack --data_path ~/Data/WaveTrackNew                       # original backbone
    python main.py -d wavetrack --data_path ... --backbone l3 --init wavetrack_best.pt  # faster variant, fine-tuned

The saved checkpoint (bevnet_<dataset>[_<backbone>].pt in the log folder) is the realtime demo's format: copy it
into MVPD_Demo/checkpoints. The test prints `moda: X%, modp: Y%, precision: Z%, recall: W%` (Hungarian matching
at 0.5 m on the test split), like MVDet/SHOT.
"""
import argparse
import datetime
import json
import os
import random
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from multiview_detector.datasets import MultiviewDataset
from multiview_detector.models.backbone.resnet import BACKBONES
from multiview_detector.models.bevnet import BEVNet
from multiview_detector.utils.heatmap import decode, focal_loss, gaussian_target
from multiview_detector.utils.projection import BevGrid, camera_grids

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
DEFAULT_CELL = {'wavetrack': 0.05, 'wildtrack': 0.1, 'multiviewx': 0.1}
DEFAULT_MARGIN = {'wavetrack': 0.5, 'wildtrack': 0.0, 'multiviewx': 0.0}
# The aux head's last conv has no bias (parameter names of the demo checkpoints), so the CenterNet prior
# p ~ 0.1 is added in the loss; otherwise every pixel starts at p = 0.5 and the aux loss swamps the BEV loss.
AUX_PRIOR = -2.19


class Logger:
    """Write stdout to the console and to log.txt."""

    def __init__(self, path):
        self.console, self.file = sys.stdout, open(path, 'w', encoding='utf-8')

    def write(self, message):
        self.console.write(message)
        self.file.write(message)

    def flush(self):
        self.console.flush()
        self.file.flush()


class Frames(torch.utils.data.Dataset):
    """(images (N, 3, H, W), BEV target (rows, cols), aux targets (N, 2, H/4, W/4)) per labelled frame."""

    def __init__(self, data, items, grid, size, sigma, aux):
        self.data, self.items, self.grid, self.size, self.sigma, self.aux = data, items, grid, size, sigma, aux

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        frame, path = self.items[index]
        positions, boxes = self.data.labels(path)
        images = []
        for cam in range(len(self.data.cams)):
            bgr = cv2.imread(self.data.image_path(cam, frame), cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f'cannot read {self.data.image_path(cam, frame)}')
            rgb = cv2.resize(bgr, self.size, interpolation=cv2.INTER_AREA)[:, :, ::-1].astype(np.float32) / 255
            images.append(((rgb - MEAN) / STD).transpose(2, 0, 1))
        target = gaussian_target(self.grid, positions, self.sigma)
        out = dict(images=torch.from_numpy(np.stack(images)), target=torch.from_numpy(target), frame=frame)
        if self.aux:
            out['aux'] = torch.from_numpy(np.stack([self.view_target(cam, b) for cam, b in enumerate(boxes)]))
        return out

    def view_target(self, cam, boxes):
        """MVDet-style image targets at 1/4 of the input size: channel 0 = feet, 1 = heads."""
        w, h = self.size[0] // 4, self.size[1] // 4
        sx, sy = w / self.data.cams[cam].image_size[0], h / self.data.cams[cam].image_size[1]
        target = np.zeros((2, h, w), np.float32)
        yy, xx = np.mgrid[0:h, 0:w]
        for xmin, ymin, xmax, ymax in boxes:
            cx = (xmin + xmax) / 2 * sx
            for channel, y in ((0, ymax * sy), (1, ymin * sy)):
                r, c = int(round(y)), int(round(cx))
                if not (-3 <= r < h + 3 and -3 <= c < w + 3):
                    continue
                target[channel] = np.maximum(target[channel],
                                             np.exp(-((yy - y) ** 2 + (xx - cx) ** 2) / (2 * self.sigma ** 2)))
                if 0 <= r < h and 0 <= c < w:
                    target[channel, r, c] = 1.0
        return target


def evaluate(dets, gts, max_dist=0.5):
    """MODA/MODP/precision/recall (%) with Hungarian matching of detections to ground truth within max_dist."""
    tp = fp = fn = 0
    distances = []
    for det, gt in zip(dets, gts):
        det = np.asarray(det, np.float64).reshape(-1, 2)
        gt = np.asarray(gt, np.float64).reshape(-1, 2)
        matched = 0
        if len(det) and len(gt):
            cost = np.hypot(det[:, None, 0] - gt[None, :, 0], det[:, None, 1] - gt[None, :, 1])
            rows, cols = linear_sum_assignment(np.where(cost <= max_dist, cost, 1e6))
            ok = cost[rows, cols] <= max_dist
            matched = int(ok.sum())
            distances += cost[rows, cols][ok].tolist()
        tp, fp, fn = tp + matched, fp + len(det) - matched, fn + len(gt) - matched
    n_gt = max(tp + fn, 1)
    return dict(moda=100 * (1 - (fp + fn) / n_gt),
                modp=100 * float(np.mean([1 - d / max_dist for d in distances])) if distances else 0.0,
                precision=100 * tp / max(tp + fp, 1), recall=100 * tp / n_gt, TP=tp, FP=fp, FN=fn)


def init_from(model, path):
    """Load every tensor of a BEVNet checkpoint whose name and shape match (e.g. the original model's trunk)."""
    source = torch.load(path, map_location='cpu', weights_only=True)
    source = source.get('model', source)
    own = model.state_dict()
    loaded = {k: v for k, v in source.items() if k in own and own[k].shape == v.shape and k != 'coords'}
    model.load_state_dict(loaded, strict=False)
    skipped = sorted(k for k in own if k not in loaded and k != 'coords')
    print(f'init from {path}: {len(loaded)} tensors loaded, {len(skipped)} newly initialised'
          + (f' ({", ".join(sorted({k.rsplit(".", 2)[0] for k in skipped}))})' if skipped else ''))


@torch.no_grad()
def test(model, loader, grids, grid, data, args, amp_dtype):
    model.eval()
    dets, gts, lines = [], [], []
    paths = dict(loader.dataset.items)
    for batch in loader:
        images = batch['images'].cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
            heat = torch.sigmoid(model(images, grids.expand(len(images), -1, -1, -1, -1)).float())[:, 0]
        for b, frame in enumerate(batch['frame'].tolist()):
            found = decode(heat[b], grid, args.cls_thres, min_dist=0.3, max_det=args.max_det)
            dets.append([d[:2] for d in found])
            gts.append(data.labels(paths[frame])[0])
            lines += [f'{frame} {x:.4f} {y:.4f} {s:.4f}' for x, y, s in found]
    return evaluate(dets, gts), lines


def main(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = MultiviewDataset(args.dataset, os.path.expanduser(args.data_path))
    cell = args.cell or DEFAULT_CELL[args.dataset]
    margin = DEFAULT_MARGIN[args.dataset] if args.margin is None else args.margin
    grid = BevGrid.covering([data.roi], cell=cell, margin=margin)
    size = (args.img_w, int(round(args.img_w * 9 / 16 / 16)) * 16)       # 960 -> 960 x 544, as the demo
    train_items = data.split(True, args.drop_ratio, args.drop_mode)
    test_items = data.split(False)

    drop_tag = 'full' if not args.drop_ratio else f'{"frame_drop" if args.drop_mode == "frame" else "drop"}_{args.drop_ratio}'
    logdir = os.path.join('logs', args.dataset, drop_tag, args.loss, args.backbone,
                          datetime.datetime.today().strftime('%Y-%m-%d_%H-%M-%S'))
    os.makedirs(logdir, exist_ok=True)
    sys.stdout = Logger(os.path.join(logdir, 'log.txt'))
    print('Settings:')
    print(vars(args))
    print(f'{args.dataset}: {len(data.cams)} cameras, {len(train_items)} train / {len(test_items)} test frames, '
          f'BEV grid {grid.shape[0]}x{grid.shape[1]} cells of {cell} m, input {size[0]}x{size[1]}')

    model = BEVNet('meanmax', None, grid.shape, 128, pretrained=True, aux_view=args.aux_view,
                   backbone=args.backbone).cuda()
    if args.init:
        init_from(model, os.path.expanduser(args.init))
    model = model.to(memory_format=torch.channels_last)
    grids = camera_grids(data.cams, grid)[None].cuda()

    loader_args = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    train_loader = torch.utils.data.DataLoader(Frames(data, train_items, grid, size, args.sigma, args.aux_view),
                                               batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_args)
    test_loader = torch.utils.data.DataLoader(Frames(data, test_items, grid, size, args.sigma, False),
                                              batch_size=args.batch_size, shuffle=False, **loader_args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = max(1, args.epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=steps, pct_start=0.05)
    amp_dtype = None
    if args.amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler('cuda', enabled=amp_dtype == torch.float16)
    scales = [float(s) for s in args.multiscale.split(',')] if args.multiscale else [1.0]

    metrics = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for step, batch in enumerate(train_loader, 1):
            images = batch['images'].cuda(non_blocking=True)
            scale = random.choice(scales)
            if scale != 1.0:   # train for the demo's smaller input sizes
                B, N, C, H, W = images.shape
                h, w = int(round(H * scale / 16)) * 16, int(round(W * scale / 16)) * 16
                images = F.interpolate(images.flatten(0, 1), (h, w), mode='bilinear', antialias=True,
                                       align_corners=False).view(B, N, C, h, w)
            target = batch['target'].cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(images, grids.expand(len(images), -1, -1, -1, -1), return_aux=args.aux_view,
                            aux_size=(size[1] // 4, size[0] // 4))
            logits, aux = out if args.aux_view else (out, None)
            loss = focal_loss(logits[:, 0], target)
            if aux is not None:
                aux_target = batch['aux'].cuda(non_blocking=True).flatten(0, 1)
                loss = loss + args.aux_weight * focal_loss(aux.flatten(0, 1) + AUX_PRIOR, aux_target)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total, count = total + loss.item(), count + 1
            if step % args.log_interval == 0:
                print(f'Train Epoch: {epoch}, Batch:{step}/{len(train_loader)}, loss: {total / count:.4f}, '
                      f'lr {scheduler.get_last_lr()[0]:.2e}, {time.time() - t0:.0f} s', flush=True)
        print(f'Train Epoch: {epoch}, loss: {total / max(count, 1):.4f}, Time: {time.time() - t0:.1f} s', flush=True)
        if args.eval_every and epoch % args.eval_every == 0 and epoch != args.epochs:
            metrics, _ = test(model, test_loader, grids, grid, data, args, amp_dtype)
            print(f'Test (epoch {epoch}) moda {metrics["moda"]:.1f}%, modp {metrics["modp"]:.1f}%')

    print('Testing...')
    metrics, lines = test(model, test_loader, grids, grid, data, args, amp_dtype)
    print('moda: {moda:.1f}%, modp: {modp:.1f}%, precision: {precision:.1f}%, recall: {recall:.1f}%'.format(**metrics))
    with open(os.path.join(logdir, 'test.txt'), 'w', encoding='utf-8') as stream:
        stream.write('\n'.join(lines) + '\n')

    name = f'bevnet_{args.dataset}' + ('' if args.backbone == 'orig' else f'_{args.backbone}') + '.pt'
    state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
    torch.save(dict(model=state, architecture='bevnet', fusion='meanmax', grid=vars(grid), img_size=size,
                    model_config=dict(backbone=args.backbone), dataset=args.dataset, aux_view=args.aux_view,
                    aux_kind='mvdet', aux_weight=args.aux_weight, thresh=args.cls_thres, epoch=args.epochs,
                    metrics={k: float(v) for k, v in metrics.items()}, config=vars(args)),
               os.path.join(logdir, name))
    with open(os.path.join(logdir, 'metrics.json'), 'w', encoding='utf-8') as stream:
        json.dump(metrics, stream, indent=2)
    print(f'saved {os.path.join(logdir, name)} (copy it into MVPD_Demo/checkpoints)')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='BEVNet (realtime demo detector)')
    parser.add_argument('-d', '--dataset', default='wavetrack', choices=['wavetrack', 'wildtrack', 'multiviewx'])
    parser.add_argument('--data_path', required=True, help='dataset root (annotations_positions, calibrations, Image_subsets)')
    parser.add_argument('--backbone', default='orig', choices=BACKBONES,
                        help='orig = original stride-8 dilated ResNet-18 (default); see '
                             'multiview_detector/models/backbone/resnet.py for the faster variants')
    parser.add_argument('--init', default=None, help='BEVNet checkpoint to start from (matching tensors only)')
    parser.add_argument('--drop_ratio', type=int, default=0, choices=[0, 20, 45, 60])
    parser.add_argument('--drop_mode', default='instance', choices=['instance', 'frame'])
    parser.add_argument('--loss', default='focal', choices=['focal'], help='CenterNet focal loss (BEVNet only)')
    parser.add_argument('--use_pseudo_labels', action='store_true', help='not supported by BEVNet')
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('-b', '--batch_size', type=int, default=2)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--img_w', type=int, default=960, help='input width; height keeps 16:9 (960 -> 544)')
    parser.add_argument('--multiscale', default='', help='e.g. "0.667,0.8,0.875,1": random input scale per batch')
    parser.add_argument('--cell', type=float, default=None, help='BEV cell (m); default 0.05 WaveTrack, 0.1 others')
    parser.add_argument('--margin', type=float, default=None, help='BEV grid margin around the ROI (m)')
    parser.add_argument('--sigma', type=float, default=2.0, help='Gaussian target sigma in cells')
    parser.add_argument('--aux_view', type=int, default=1, choices=[0, 1], help='per-view foot/head heads')
    parser.add_argument('--aux_weight', type=float, default=1.0)
    parser.add_argument('--cls_thres', type=float, default=0.4)
    parser.add_argument('--max_det', type=int, default=100)
    parser.add_argument('--amp', type=int, default=1, choices=[0, 1], help='mixed precision')
    parser.add_argument('--eval_every', type=int, default=0, help='also test every N epochs (0 = only at the end)')
    parser.add_argument('-j', '--num_workers', type=int, default=4)
    parser.add_argument('--log_interval', type=int, default=50)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    if args.use_pseudo_labels:
        parser.error('BEVNet does not support pseudo labels')
    args.aux_view = bool(args.aux_view)
    main(args)
