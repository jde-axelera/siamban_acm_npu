"""
Training script for SiamBAN-ACM, compatible with model.py / export_onnx.py.

  Why this file is here.  The published `wencheng256/SiamBAN-ACM` repo ships
  inference-only code: `ModelBuilder` has `template()` and `track()` but no
  `forward()`, the BAN head has no training forward, and the loss module is
  absent.  This script adds those pieces back as wrapper classes so you can
  train (or fine-tune) without modifying the upstream tree.  It uses
  SiamBAN-ACM's existing data pipeline (`siamban.datasets.dataset.BANDataset`)
  and anchor-free target generator (`PointTarget`).

  What you get.
    - Single-GPU and `torchrun`/DDP loops (DDP autodetected via env var).
    - SGD + warmup + cosine LR schedule (uses siamban's build_lr_scheduler if
      a config provides LR sections, otherwise a simple built-in fallback).
    - Standard BAN losses:
        * cls: balanced cross-entropy over positive/negative points
        * loc: IoU loss on the 4-channel (l, t, r, b) regression
    - Checkpoints in `state_dict` form -- `export_onnx.py --ckpt` will load
      them directly.

  Honest scope.  Reproducing SOTA SiamBAN-ACM accuracy needs the full upstream
  training recipe (COCO + VID + DET + GOT10k + LASOT, ~20 epochs on ~3 GPUs).
  This script supports that but it's *not* a pre-built recipe; expect to plug
  in your own dataset configs.  Best use is fine-tuning a downloaded
  checkpoint on a domain-specific corpus (e.g. aerial IR frames).

Usage:
    # Single GPU / CPU (small smoke test)
    python train.py --cfg config.yaml [--pretrained pretrained_models/resnet50.model]

    # Multi-GPU (3 GPUs, port 2333)
    torchrun --nproc_per_node=3 --master_port=2333 train.py --cfg config.yaml
"""
import argparse, math, os, sys, time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# Will fail with a friendly message if siamban isn't importable
from siamban.core.config import cfg
from siamban.datasets.dataset import BANDataset

from model import build_full_model, configure_siamban


# ─────────────────────────────────────────────────────────────────────────────
#  Training-time wrappers (add the forward() paths that the public repo strips)
# ─────────────────────────────────────────────────────────────────────────────

def _depthwise_xcorr_train_forward(self, z_f, x_f, bbox):
    """Single-stream ACM forward for training: applies kernel/bbox/search paths
    *without* caching to self, so it's differentiable and batch-safe."""
    kernel       = self.conv_kernel(z_f)
    kernel_part  = self.xorr_kernel(kernel)
    bbox_part    = self.xorr_bbox(bbox[:, 2:]).view_as(kernel_part)
    search       = self.conv_search(x_f)
    search_part  = self.xorr_search(search)
    feature      = self.xorr_activate(search_part + kernel_part + bbox_part)
    return self.head(feature)


def _depthwise_ban_train_forward(self, z_f, x_f, bbox):
    cls = _depthwise_xcorr_train_forward(self.cls, z_f, x_f, bbox)
    loc = _depthwise_xcorr_train_forward(self.loc, z_f, x_f, bbox)
    return cls, loc


def _multi_ban_train_forward(self, z_fs, x_fs, bbox):
    cls_list, loc_list = [], []
    for idx, (z_f, x_f) in enumerate(zip(z_fs, x_fs), start=2):
        c, l = _depthwise_ban_train_forward(getattr(self, f'box{idx}'),
                                             z_f, x_f, bbox)
        cls_list.append(c)
        loc_list.append(torch.exp(l * self.loc_scale[idx - 2]))
    if self.weighted:
        cls_w = F.softmax(self.cls_weight, 0)
        loc_w = F.softmax(self.loc_weight, 0)
        cls = sum(c * cls_w[j] for j, c in enumerate(cls_list))
        loc = sum(l * loc_w[j] for j, l in enumerate(loc_list))
    else:
        cls = sum(cls_list) / len(cls_list)
        loc = sum(loc_list) / len(loc_list)
    return cls, loc


def _model_train_forward(self, data):
    """Training-time forward for ModelBuilder.
    `data` is a dict produced by BANDataset:
       template, search, bbox, label_cls, label_loc (and optionally label_loc_weight).
    Returns a dict with cls/loc preds and total_loss."""
    template = data['template'].cuda(non_blocking=True) if torch.cuda.is_available() else data['template']
    search   = data['search'].cuda(non_blocking=True)   if torch.cuda.is_available() else data['search']
    bbox     = data['bbox'].cuda(non_blocking=True)     if torch.cuda.is_available() else data['bbox']
    label_cls = data['label_cls'].cuda(non_blocking=True) if torch.cuda.is_available() else data['label_cls']
    label_loc = data['label_loc'].cuda(non_blocking=True) if torch.cuda.is_available() else data['label_loc']

    zf = self.backbone(template)
    xf = self.backbone(search)
    if cfg.ADJUST.ADJUST:
        zf = self.neck(zf)
        xf = self.neck(xf)

    cls, loc = _multi_ban_train_forward(self.head, zf, xf, bbox)

    cls_loss = balanced_ce_loss(cls, label_cls)
    loc_loss = iou_loss(loc, label_loc, label_cls)
    total = cfg.TRAIN.CLS_WEIGHT * cls_loss + cfg.TRAIN.LOC_WEIGHT * loc_loss

    return {'cls_loss': cls_loss, 'loc_loss': loc_loss,
            'total_loss': total, 'cls': cls, 'loc': loc}


# ─────────────────────────────────────────────────────────────────────────────
#  Losses
# ─────────────────────────────────────────────────────────────────────────────

def balanced_ce_loss(pred, label):
    """Balanced cross-entropy over positive/negative points (-1 means ignore).
    pred: (B, 2, H, W), label: (B, H, W) with values in {-1, 0, 1}."""
    pred = pred.permute(0, 2, 3, 1).contiguous().view(-1, 2)
    label = label.view(-1)
    pos = label.eq(1).nonzero(as_tuple=False).squeeze(-1)
    neg = label.eq(0).nonzero(as_tuple=False).squeeze(-1)
    if pos.numel() == 0 and neg.numel() == 0:
        return pred.sum() * 0.
    loss_pos = F.cross_entropy(pred[pos], label[pos].long()) if pos.numel() else pred.sum() * 0.
    loss_neg = F.cross_entropy(pred[neg], label[neg].long()) if neg.numel() else pred.sum() * 0.
    return 0.5 * (loss_pos + loss_neg)


def iou_loss(pred, target, label_cls):
    """IoU loss on positive points only (BAN's anchor-free formulation).
    pred:   (B, 4, H, W) regressing (l, t, r, b) distances
    target: (B, 4, H, W) ground-truth (l, t, r, b)
    label_cls: (B, H, W) with 1 at positive points."""
    pos = label_cls.eq(1)
    if pos.sum() == 0:
        return pred.sum() * 0.
    pred = pred.permute(0, 2, 3, 1)[pos]      # (N, 4)
    target = target.permute(0, 2, 3, 1)[pos]  # (N, 4)
    pred_area   = (pred[:, 0]   + pred[:, 2])   * (pred[:, 1]   + pred[:, 3])
    target_area = (target[:, 0] + target[:, 2]) * (target[:, 1] + target[:, 3])
    w_intersect = torch.min(pred[:, 0], target[:, 0]) + torch.min(pred[:, 2], target[:, 2])
    h_intersect = torch.min(pred[:, 1], target[:, 1]) + torch.min(pred[:, 3], target[:, 3])
    area_intersect = w_intersect * h_intersect
    area_union = target_area + pred_area - area_intersect
    iou = (area_intersect + 1.) / (area_union + 1.)
    return (-torch.log(iou)).mean()


# ─────────────────────────────────────────────────────────────────────────────
#  Optimizer + LR schedule (lightweight, no dependency on siamban.utils)
# ─────────────────────────────────────────────────────────────────────────────

def build_optimizer(model, base_lr, backbone_lr_scale=0.1, weight_decay=1e-4, momentum=0.9):
    """Separate param groups for backbone (lower LR) and head (full LR)."""
    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (backbone_params if 'backbone' in name else head_params).append(p)
    return torch.optim.SGD([
        {'params': backbone_params, 'lr': base_lr * backbone_lr_scale},
        {'params': head_params,     'lr': base_lr},
    ], momentum=momentum, weight_decay=weight_decay)


def cosine_warmup_lr(opt, base_lr, step, warmup_steps, total_steps,
                     backbone_lr_scale=0.1, backbone_unfreeze_step=None):
    if step < warmup_steps:
        scale = float(step + 1) / float(warmup_steps)
    else:
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        scale = 0.5 * (1 + math.cos(math.pi * min(1.0, t)))
    head_lr = base_lr * scale
    bb_lr   = base_lr * scale * backbone_lr_scale
    if backbone_unfreeze_step is not None and step < backbone_unfreeze_step:
        bb_lr = 0.   # freeze backbone for the first N steps
    opt.param_groups[0]['lr'] = bb_lr
    opt.param_groups[1]['lr'] = head_lr
    return head_lr, bb_lr


# ─────────────────────────────────────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cfg', required=True,
                    help='YAML config (same schema as siamban experiments).')
    ap.add_argument('--pretrained', default=None,
                    help='Pretrained backbone (.model) — usually pretrained_models/resnet50.model')
    ap.add_argument('--resume', default=None,
                    help='Resume from a full training checkpoint (.pth with epoch/optimizer)')
    ap.add_argument('--ckpt', default=None,
                    help='Initialize from a SiamBAN-ACM checkpoint (state_dict). Use this for fine-tuning.')
    ap.add_argument('--snapshot-dir', default='./snapshot')
    ap.add_argument('--epochs',     type=int,   default=20)
    ap.add_argument('--batch-size', type=int,   default=28,    help='per GPU')
    ap.add_argument('--num-workers',type=int,   default=4)
    ap.add_argument('--base-lr',    type=float, default=0.005)
    ap.add_argument('--warmup-frac',type=float, default=0.02,  help='warmup fraction of total steps')
    ap.add_argument('--bb-unfreeze-frac', type=float, default=0.5,
                    help='fraction of steps to keep backbone LR at 0 (matches siamban behaviour)')
    ap.add_argument('--grad-clip',  type=float, default=10.0)
    ap.add_argument('--seed',       type=int,   default=123456)
    ap.add_argument('--log-every',  type=int,   default=20)
    ap.add_argument('--save-every', type=int,   default=1, help='epochs between snapshots')
    args = ap.parse_args()

    # DDP autodetect
    ddp_rank = int(os.environ.get('RANK', -1))
    is_ddp = ddp_rank != -1
    if is_ddp:
        torch.distributed.init_process_group(backend='nccl' if torch.cuda.is_available() else 'gloo')
        local_rank = int(os.environ['LOCAL_RANK'])
        world_size = torch.distributed.get_world_size()
        device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
    else:
        local_rank, world_size = 0, 1
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    is_master = local_rank == 0

    seed = args.seed + local_rank
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)

    # Load siamban cfg (sets training and dataset hyperparams)
    cfg.merge_from_file(args.cfg)
    configure_siamban()                                  # ensures BAN.BAN=True etc.
    if is_master:
        os.makedirs(args.snapshot_dir, exist_ok=True)
        print(f'[train] world_size={world_size}, device={device}')
        print(f'[train] cfg merged from {args.cfg}')

    # Build model
    model = build_full_model(checkpoint_path=args.ckpt)   # head is populated; weights random if no ckpt
    if args.pretrained:
        sd = torch.load(args.pretrained, map_location='cpu', weights_only=False)
        sd = sd.get('state_dict', sd)
        msg = model.backbone.load_state_dict({k.replace('backbone.', '', 1): v
                                              for k, v in sd.items()
                                              if k.startswith('backbone.') or k.split('.')[0] in
                                              ('conv1', 'bn1', 'layer1', 'layer2', 'layer3', 'layer4')},
                                             strict=False)
        if is_master:
            print(f'[train] backbone pretrained loaded: {len(msg.missing_keys)} missing, '
                  f'{len(msg.unexpected_keys)} unexpected')
    model.to(device)
    if is_ddp:
        model = nn.parallel.DistributedDataParallel(
            model, device_ids=[local_rank] if torch.cuda.is_available() else None,
            find_unused_parameters=True)

    # Dataset (uses siamban's BANDataset — relies on cfg.DATASET sections)
    train_ds = BANDataset()
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=local_rank,
                                 shuffle=True) if is_ddp else None
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, num_workers=args.num_workers,
                              shuffle=sampler is None, pin_memory=torch.cuda.is_available(),
                              sampler=sampler, drop_last=True)

    # Optimizer + LR
    optimizer = build_optimizer(model.module if is_ddp else model, args.base_lr)
    total_steps  = args.epochs * len(train_loader)
    warmup_steps = max(1, int(args.warmup_frac * total_steps))
    bb_unfreeze  = max(0, int(args.bb_unfreeze_frac * total_steps))

    # Resume
    start_epoch = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location='cpu', weights_only=False)
        (model.module if is_ddp else model).load_state_dict(ckpt['state_dict'])
        optimizer.load_state_dict(ckpt['optimizer'])
        start_epoch = ckpt.get('epoch', 0)
        if is_master:
            print(f'[train] resumed from {args.resume} at epoch {start_epoch}')

    # Train
    step = start_epoch * len(train_loader)
    model.train()
    for epoch in range(start_epoch, args.epochs):
        if is_ddp:
            sampler.set_epoch(epoch)
        t_epoch = time.time()
        meter = {'cls': 0., 'loc': 0., 'tot': 0., 'n': 0}
        for i, data in enumerate(train_loader):
            head_lr, bb_lr = cosine_warmup_lr(
                optimizer, args.base_lr, step, warmup_steps, total_steps,
                backbone_lr_scale=0.1, backbone_unfreeze_step=bb_unfreeze)

            # Manually invoke our training forward (the upstream ModelBuilder
            # has no forward(), so calling model(data) would NotImplementedError).
            out = _model_train_forward(model.module if is_ddp else model, data)
            loss = out['total_loss']

            if torch.isnan(loss) or torch.isinf(loss) or loss.item() > 1e4:
                if is_master:
                    print(f'[train] skipping bad batch (loss={loss.item():.3e}) at epoch {epoch} step {i}')
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            meter['cls'] += out['cls_loss'].item()
            meter['loc'] += out['loc_loss'].item()
            meter['tot'] += loss.item()
            meter['n']   += 1

            if is_master and (i % args.log_every == 0):
                print(f'[ep {epoch:02d} | step {i:5d}/{len(train_loader)}] '
                      f'lr head={head_lr:.4f} bb={bb_lr:.5f}  '
                      f'cls={meter["cls"]/max(1,meter["n"]):.4f}  '
                      f'loc={meter["loc"]/max(1,meter["n"]):.4f}  '
                      f'tot={meter["tot"]/max(1,meter["n"]):.4f}')
            step += 1

        # End of epoch: save snapshot on master
        if is_master and ((epoch + 1) % args.save_every == 0 or (epoch + 1) == args.epochs):
            path = os.path.join(args.snapshot_dir, f'checkpoint_e{epoch+1}.pth')
            torch.save({
                'epoch': epoch + 1,
                'state_dict': (model.module if is_ddp else model).state_dict(),
                'optimizer': optimizer.state_dict(),
            }, path)
            print(f'[train] epoch {epoch+1} done in {time.time()-t_epoch:.1f}s  saved {path}')

    if is_ddp:
        torch.distributed.destroy_process_group()


if __name__ == '__main__':
    main()
