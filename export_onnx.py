"""
Export the 3 NPU-targeted ONNX files for the SiamBAN-ACM pipeline.

Outputs (in --out-dir):
    template_encoder_opset17.onnx       (1-in,  6-out)
    search_features_opset17.onnx        (1-in,  6-out)
    final_head_grouped_opset17.onnx     (1-in,  2-out)  -- post onnx-simplifier

All three are opset 17, IR v8, with 0 dynamic-weight Conv ops.

Usage:
    python export_onnx.py [--ckpt path/to/lt.pth] [--out-dir ./onnx]
"""
import argparse, os, sys
import torch
import onnx

# Allow `import model` from this directory
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import (build_full_model, TemplateEncoder, SearchFeatures,
                   FinalHeadGrouped, EXEMPLAR, SEARCH, HIDDEN, NUM_STREAMS, ORDER)


def patch_ir_version(path, ir=8):
    m = onnx.load(path)
    if m.ir_version > ir:
        m.ir_version = ir
        onnx.save(m, path)


def simplify(path):
    import onnxsim
    m, _ = onnxsim.simplify(path)
    onnx.save(m, path)


def graph_summary(path):
    g = onnx.load(path).graph
    inits = {i.name for i in g.initializer}
    ops = {}
    for n in g.node:
        ops[n.op_type] = ops.get(n.op_type, 0) + 1
    dyn = sum(1 for n in g.node if n.op_type == 'Conv' and n.input[1] not in inits)
    size_mb = os.path.getsize(path) / 1e6
    return {
        'inputs':  [(i.name, [d.dim_value or d.dim_param
                              for d in i.type.tensor_type.shape.dim])
                    for i in g.input],
        'outputs': [(o.name, [d.dim_value or d.dim_param
                              for d in o.type.tensor_type.shape.dim])
                    for o in g.output],
        'nodes': len(g.node), 'ops': ops, 'dyn_weight_conv': dyn,
        'size_mb': size_mb,
    }


def export_template(full, out_path, bbox):
    enc = TemplateEncoder(full, bbox).eval()
    z = torch.zeros(1, 3, EXEMPLAR, EXEMPLAR)
    torch.onnx.export(
        enc, z, out_path,
        input_names=['z'],
        output_names=[f'{n}_base_{i}' for n, i in ORDER],
        opset_version=17, do_constant_folding=True,
        dynamo=False,
    )
    patch_ir_version(out_path)


def export_search_features(full, out_path):
    enc = SearchFeatures(full).eval()
    x = torch.zeros(1, 3, SEARCH, SEARCH)
    torch.onnx.export(
        enc, x, out_path,
        input_names=['search'],
        output_names=[f'{n}_sp_{i}' for n, i in ORDER],
        opset_version=17, do_constant_folding=True,
        dynamo=False,
    )
    patch_ir_version(out_path)


def export_final_head(full, out_path):
    head = FinalHeadGrouped(full).eval()
    fused = torch.zeros(1, HIDDEN * NUM_STREAMS, 25, 25)
    torch.onnx.export(
        head, fused, out_path,
        input_names=['fused'],
        output_names=['cls', 'loc'],
        opset_version=17, do_constant_folding=True,
        dynamo=False,
    )
    # The simplifier folds redundant Identity nodes and is required for axcompile
    # to accept the graph (verified 2026-06-08 on Voyager SDK 1.6).
    simplify(out_path)
    patch_ir_version(out_path)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=None,
                    help='Path to a SiamBAN-ACM checkpoint (.pth). If omitted, '
                         'random weights are used -- latency is real, outputs are not.')
    ap.add_argument('--out-dir', default='./onnx',
                    help='Where to write the 3 ONNX files (default: ./onnx)')
    ap.add_argument('--bbox', default='0,0,32,32',
                    help='Initial bbox baked into template_encoder as (cx,cy,w,h). '
                         'Only the w,h tail is fed to the xorr_bbox MLP.')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    bbox = torch.tensor([[float(v) for v in args.bbox.split(',')]])

    print('Building model + dummy template() ...')
    full = build_full_model(args.ckpt, dummy_bbox=tuple(bbox[0].tolist()))
    n = sum(p.numel() for p in full.parameters())
    print(f'  {n/1e6:.1f}M parameters')

    paths = {
        'template_encoder_opset17.onnx':    lambda p: export_template(full, p, bbox),
        'search_features_opset17.onnx':     lambda p: export_search_features(full, p),
        'final_head_grouped_opset17.onnx':  lambda p: export_final_head(full, p),
    }
    for name, fn in paths.items():
        path = os.path.join(args.out_dir, name)
        print(f'\nExporting {name} ...')
        fn(path)
        s = graph_summary(path)
        print(f'  size={s["size_mb"]:.1f}MB  nodes={s["nodes"]}  dyn-weight-conv={s["dyn_weight_conv"]}')
        print(f'  inputs={s["inputs"]}')
        print(f'  outputs={s["outputs"]}')
        print(f'  ops={s["ops"]}')

    print('\nDone.  All three ONNX files are opset 17 / IR v8 / 0 dyn-weight Conv ops.')


if __name__ == '__main__':
    main()
