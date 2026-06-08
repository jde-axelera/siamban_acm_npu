"""
SiamBAN-ACM model definitions wrapped into 3 NPU-targetable sub-graphs.

  1. TemplateEncoder      — backbone + neck + ACM kernel-side path
                            Input:  template image (1, 3, 127, 127)
                            Output: 6 base tensors (1, 256, 1, 1) = (kernel_part + bbox_part)
                                    per (box{2,3,4} x {cls, loc})
                            Runs ONCE per target on NPU.

  2. SearchFeatures       — backbone + neck + ACM search-side path
                            Input:  search image (1, 3, 255, 255)
                            Output: 6 search_part tensors (1, 256, 25, 25)
                            Runs EVERY FRAME on NPU.

  3. FinalHeadGrouped     — per-stream (xorr_activate + head) fused into one
                            grouped-conv graph that the axcompile quantizer accepts.
                            Input:  (1, 1536, 25, 25)  = concat(search_part_i + base_i)
                            Output: cls (1, 2, 25, 25), loc (1, 4, 25, 25) — weighted
                                    fusion across the 3 layers baked into Conv weights.
                            Runs EVERY FRAME on NPU.

The full per-frame compute graph is:
    search image ──> [SearchFeatures NPU] ──> 6 sp ─┐
                                                    │  + (host CPU)
    template_bases (cached from TemplateEncoder) ──┴── fused (1,1536,25,25)
                                                                 │
                                                    [FinalHeadGrouped NPU]
                                                                 ▼
                                                            cls, loc

Why grouped convs?  The natural rewrite (`torch.split` -> 6 streams -> Add) is
rejected by axcompile's quantizer ("core graph has several inputs ...").
Grouped Conv2d (groups=6) and channel-stacked BatchNorm are mathematically
equivalent but appear to the compiler as a single sequential graph.

Requires `siamban` (https://github.com/wencheng256/SiamBAN-ACM) on PYTHONPATH.
"""
import torch
import torch.nn as nn
from yacs.config import CfgNode as CN


# (branch_name, layer_index) in the order that channels appear in the fused tensor
ORDER = [('cls', 2), ('loc', 2), ('cls', 3), ('loc', 3), ('cls', 4), ('loc', 4)]
NUM_STREAMS = len(ORDER)        # 6
EXEMPLAR    = 127               # template input size
SEARCH      = 255               # search input size
HIDDEN      = 256               # ACM hidden channel dim


def configure_siamban():
    """Set the siamban.cfg singleton to LaSOT-style SiamBAN-ACM defaults."""
    from siamban.core.config import cfg
    cfg.BACKBONE.TYPE              = 'resnet50'
    cfg.BACKBONE.KWARGS            = CN(new_allowed=True)
    cfg.BACKBONE.KWARGS.used_layers = [2, 3, 4]
    cfg.ADJUST.ADJUST              = True
    cfg.ADJUST.TYPE                = 'AdjustAllLayer'
    cfg.ADJUST.KWARGS              = CN(new_allowed=True)
    cfg.ADJUST.KWARGS.in_channels  = [512, 1024, 2048]
    cfg.ADJUST.KWARGS.out_channels = [HIDDEN, HIDDEN, HIDDEN]
    cfg.BAN.BAN                    = True
    cfg.BAN.TYPE                   = 'MultiBAN'
    cfg.BAN.KWARGS                 = CN(new_allowed=True)
    cfg.BAN.KWARGS.in_channels     = [HIDDEN, HIDDEN, HIDDEN]
    cfg.BAN.KWARGS.cls_out_channels = 2
    cfg.BAN.KWARGS.weighted        = True


def build_full_model(checkpoint_path=None, dummy_bbox=(0., 0., 32., 32.)):
    """Build a SiamBAN-ACM ModelBuilder, optionally loading a checkpoint, and run
    template() with `dummy_bbox` so that head.box*.{cls,loc}.kernel_part /
    bbox_part are populated.  Returns the model in eval mode."""
    configure_siamban()
    from siamban.models.model_builder import ModelBuilder
    model = ModelBuilder().eval()
    if checkpoint_path:
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        sd = ckpt.get('state_dict', ckpt.get('model', ckpt))
        model.load_state_dict(sd, strict=False)
        print(f'[model.py] Loaded checkpoint {checkpoint_path}')
    z = torch.zeros(1, 3, EXEMPLAR, EXEMPLAR)
    bbox = torch.tensor([list(dummy_bbox)])
    with torch.no_grad():
        model.template(z, bbox)
    return model


# ─────────────────────────────────────────────────────────────────────────────
# 1. Template encoder
# ─────────────────────────────────────────────────────────────────────────────
class TemplateEncoder(nn.Module):
    """Runs ONCE per target. Outputs the 6 (kernel_part + bbox_part) tensors
    that the search-side head needs.  bbox is baked from `bbox_used` at export
    time -- re-export per target if the bbox aspect ratio matters in your
    training regime (in many SiamBAN-ACM checkpoints the bbox MLP barely
    matters because it's small; check before relying on a single export)."""
    def __init__(self, full_model, bbox_used):
        super().__init__()
        self.backbone = full_model.backbone
        self.neck     = full_model.neck
        self.head     = full_model.head
        self.register_buffer('bbox', bbox_used)

    def forward(self, z):
        zf = self.neck(self.backbone(z))
        outs = []
        for i, zfi in enumerate(zf, start=2):
            box = getattr(self.head, f'box{i}')
            for name in ('cls', 'loc'):
                br = getattr(box, name)
                k = br.xorr_kernel(br.conv_kernel(zfi))
                b = br.xorr_bbox(self.bbox[:, 2:]).view_as(k)
                outs.append(k + b)
        return tuple(outs)        # 6 tensors of (1, 256, 1, 1)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Search features (per-frame NPU stage A)
# ─────────────────────────────────────────────────────────────────────────────
class SearchFeatures(nn.Module):
    """Per-frame NPU stage A. Outputs 6 search_part tensors, one per
    box{2,3,4} x {cls,loc} stream.  No data-dependent conv weights."""
    def __init__(self, full_model):
        super().__init__()
        self.backbone = full_model.backbone
        self.neck     = full_model.neck
        self.head     = full_model.head

    def forward(self, x):
        xf = self.neck(self.backbone(x))
        outs = []
        for i, xfi in enumerate(xf, start=2):
            box = getattr(self.head, f'box{i}')
            for name in ('cls', 'loc'):
                br = getattr(box, name)
                outs.append(br.xorr_search(br.conv_search(xfi)))
        return tuple(outs)        # 6 tensors of (1, 256, 25, 25)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Final head (grouped-conv rewrite, per-frame NPU stage C)
# ─────────────────────────────────────────────────────────────────────────────
def _stack_bn(modules):
    """Concatenate 6 BatchNorm2d(256) into one BatchNorm2d(1536)."""
    big = nn.BatchNorm2d(HIDDEN * len(modules))
    with torch.no_grad():
        big.weight.copy_(torch.cat([m.weight for m in modules]))
        big.bias.copy_(  torch.cat([m.bias   for m in modules]))
        big.running_mean.copy_(torch.cat([m.running_mean for m in modules]))
        big.running_var .copy_(torch.cat([m.running_var  for m in modules]))
        big.eps = modules[0].eps
    big.eval()
    return big


def _stack_conv(modules, groups):
    """Concatenate per-stream Conv2d(256, 256, k, padding) into one grouped Conv."""
    out_ch = modules[0].out_channels
    in_ch  = modules[0].in_channels
    k      = modules[0].kernel_size[0]
    p      = modules[0].padding[0]
    bias   = modules[0].bias is not None
    big = nn.Conv2d(in_ch * groups, out_ch * groups, kernel_size=k, padding=p,
                    groups=groups, bias=bias)
    with torch.no_grad():
        big.weight.copy_(torch.cat([m.weight for m in modules], dim=0))
        if bias:
            big.bias.copy_(torch.cat([m.bias for m in modules]))
    return big


class FinalHeadGrouped(nn.Module):
    """Equivalent to 6 independent (xorr_activate + head) streams expressed as
    grouped convs / channel-stacked BatchNorms.  Includes the final
    softmax(cls_weight) / softmax(loc_weight) weighted sum across the 3 layers
    so the output is the same (cls (1,2,25,25), loc (1,4,25,25)).

    Architecture per ACM xorr_activate:  BN -> ReLU -> Conv3x3 -> BN -> ReLU
    Architecture per ACM head:           Conv3x3 -> BN -> ReLU -> Conv3x3"""
    def __init__(self, full_model):
        super().__init__()
        streams = [getattr(getattr(full_model.head, f'box{i}'), name)
                   for name, i in ORDER]

        # xorr_activate
        self.bn0   = _stack_bn  ([s.xorr_activate[0] for s in streams])
        self.conv0 = _stack_conv([s.xorr_activate[2] for s in streams], groups=NUM_STREAMS)
        self.bn1   = _stack_bn  ([s.xorr_activate[3] for s in streams])
        # head[0..2]
        self.conv1 = _stack_conv([s.head[0] for s in streams], groups=NUM_STREAMS)
        self.bn2   = _stack_bn  ([s.head[1] for s in streams])

        # head[3]: out_ch differs between cls (2) and loc (4); build two final
        # convs that read the full 1536-ch tensor but use masked weights so each
        # only reads its own subset of 3 streams worth of channels.
        cls_idx = [k for k, (n, _) in enumerate(ORDER) if n == 'cls']     # [0, 2, 4]
        loc_idx = [k for k, (n, _) in enumerate(ORDER) if n == 'loc']     # [1, 3, 5]
        cls_w = torch.zeros(2 * 3, HIDDEN * NUM_STREAMS, 3, 3)
        cls_b = torch.zeros(2 * 3)
        loc_w = torch.zeros(4 * 3, HIDDEN * NUM_STREAMS, 3, 3)
        loc_b = torch.zeros(4 * 3)
        for j, k in enumerate(cls_idx):
            cls_w[j*2:(j+1)*2, k*HIDDEN:(k+1)*HIDDEN] = streams[k].head[3].weight
            cls_b[j*2:(j+1)*2] = streams[k].head[3].bias
        for j, k in enumerate(loc_idx):
            loc_w[j*4:(j+1)*4, k*HIDDEN:(k+1)*HIDDEN] = streams[k].head[3].weight
            loc_b[j*4:(j+1)*4] = streams[k].head[3].bias

        self.cls_conv = nn.Conv2d(HIDDEN * NUM_STREAMS,  2 * 3, kernel_size=3, padding=1, bias=True)
        self.loc_conv = nn.Conv2d(HIDDEN * NUM_STREAMS,  4 * 3, kernel_size=3, padding=1, bias=True)
        with torch.no_grad():
            self.cls_conv.weight.copy_(cls_w); self.cls_conv.bias.copy_(cls_b)
            self.loc_conv.weight.copy_(loc_w); self.loc_conv.bias.copy_(loc_b)

        # loc_scale repeats per output channel of each loc stream (4 channels each)
        loc_scales_per_ch = torch.cat([full_model.head.loc_scale[i-2].expand(4)
                                       for _, i in [(n, i) for n, i in ORDER if n == 'loc']])
        self.register_buffer('loc_scale_per_ch', loc_scales_per_ch)
        # softmax fusion weights (computed at export time -- assumes the
        # checkpoint's weighted-fusion behaviour is target-independent)
        self.register_buffer('cls_w', torch.softmax(full_model.head.cls_weight, 0))
        self.register_buffer('loc_w', torch.softmax(full_model.head.loc_weight, 0))

    def forward(self, fused):     # fused: (1, 1536, 25, 25)
        x = nn.functional.relu(self.bn0(fused), inplace=False)
        x = self.conv0(x)
        x = nn.functional.relu(self.bn1(x), inplace=False)
        x = self.conv1(x)
        x = nn.functional.relu(self.bn2(x), inplace=False)
        cls_all = self.cls_conv(x)                                  # (1, 6, 25, 25)
        loc_all = self.loc_conv(x)                                  # (1, 12, 25, 25)
        loc_all = torch.exp(loc_all * self.loc_scale_per_ch.view(1, -1, 1, 1))
        cls = (cls_all.view(1, 3, 2, 25, 25)
               * self.cls_w.view(1, 3, 1, 1, 1)).sum(dim=1)         # (1, 2, 25, 25)
        loc = (loc_all.view(1, 3, 4, 25, 25)
               * self.loc_w.view(1, 3, 1, 1, 1)).sum(dim=1)         # (1, 4, 25, 25)
        return cls, loc
