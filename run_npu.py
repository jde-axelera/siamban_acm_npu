"""
Run the 3-stage SiamBAN-ACM pipeline on Axelera Metis with a dummy pass and a
100-frame video benchmark.

Pipeline (per frame):
    [NPU]  search_features  -> 6 search_part tensors
    [host] add base_i + search_part_i, concat -> (1, 1536, 25, 25), quantize
    [NPU]  final_head       -> cls (1, 2, 25, 25), loc (1, 4, 25, 25)

Template encoder runs ONCE per target.

Usage (with the default paths produced by ./compile.sh):
    python run_npu.py [--video PATH] [--frames N] [--bbox x,y,w,h] [--aipu_cores 4]
"""
import argparse, os, time
import numpy as np
import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TMPL    = f'{HERE}/compiled/template/compiled_model/model.json'
DEFAULT_SFEATS  = f'{HERE}/compiled/search_features/compiled_model/model.json'
DEFAULT_HEAD    = f'{HERE}/compiled/final_head/compiled_model/model.json'

EXEMPLAR, SEARCH = 127, 255
CTX_AMT          = 0.5     # pysot context-amount


# ── Axelera Metis runtime wrapper ────────────────────────────────────────────
class AxModel:
    """Single-input N-output Axelera Metis model."""
    def __init__(self, ctx, model_path, aipu_cores=4):
        self.model = ctx.load_model(model_path)
        self.input_infos  = self.model.inputs()
        self.output_infos = self.model.outputs()
        self.input_buffers  = [np.zeros(t.shape, np.int8) for t in self.input_infos]
        self.output_buffers = [np.zeros(t.shape, np.int8) for t in self.output_infos]
        conn = ctx.device_connect(None, 1)
        self.instance = conn.load_model_instance(self.model, num_sub_devices=1, aipu_cores=aipu_cores)

    @staticmethod
    def quantize(arr_nchw, info):
        """float32 (N, C, H, W) -> int8 NHWC matching `info.shape` with padding."""
        arr = arr_nchw
        if arr.ndim == 4 and arr.shape[1] in (3, 256, 1536):
            arr = arr.transpose(0, 2, 3, 1)
        q = np.clip(np.round(arr / info.scale + info.zero_point), -128, 127).astype(np.int8)
        if info.padding and any(p != (0, 0) for p in info.padding):
            q = np.pad(q, info.padding, constant_values=info.zero_point)
        return q.reshape(info.shape).astype(np.int8)

    @staticmethod
    def dequantize(buf, info):
        out = buf
        if info.padding and any(p != (0, 0) for p in info.padding):
            out = out[tuple(slice(b, -e or None) for b, e in info.padding)]
        result = (out.astype(np.float32) - info.zero_point) * info.scale
        return result.transpose(0, 3, 1, 2) if result.ndim == 4 else result

    def run(self, int8_inputs):
        t0 = time.perf_counter()
        for i, b in enumerate(int8_inputs):
            self.input_buffers[i][:] = b
        self.instance.run(self.input_buffers, self.output_buffers)
        outs = [self.dequantize(self.output_buffers[i], self.output_infos[i])
                for i in range(len(self.output_infos))]
        return outs, (time.perf_counter() - t0) * 1000


# ── pysot-style search-window crop ───────────────────────────────────────────
def get_subwindow(im, cx, cy, model_sz, original_sz, avg_chans):
    sz, im_sz, c = original_sz, im.shape, (original_sz + 1) / 2
    xmin = np.floor(cx - c + 0.5); xmax = xmin + sz - 1
    ymin = np.floor(cy - c + 0.5); ymax = ymin + sz - 1
    lp = int(max(0., -xmin)); tp = int(max(0., -ymin))
    rp = int(max(0., xmax - im_sz[1] + 1)); bp = int(max(0., ymax - im_sz[0] + 1))
    xmin += lp; xmax += lp; ymin += tp; ymax += tp
    r, c_, k = im.shape
    if any([tp, bp, lp, rp]):
        te = np.zeros((r + tp + bp, c_ + lp + rp, k), np.uint8)
        te[tp:tp+r, lp:lp+c_, :] = im
        if tp: te[:tp, lp:lp+c_, :] = avg_chans
        if bp: te[r+tp:, lp:lp+c_, :] = avg_chans
        if lp: te[:, :lp, :] = avg_chans
        if rp: te[:, c_+lp:, :] = avg_chans
        patch = te[int(ymin):int(ymax+1), int(xmin):int(xmax+1), :]
    else:
        patch = im[int(ymin):int(ymax+1), int(xmin):int(xmax+1), :]
    if model_sz != original_sz:
        patch = cv2.resize(patch, (model_sz, model_sz))
    return patch


def to_nchw(hwc_bgr):
    return hwc_bgr.astype(np.float32).transpose(2, 0, 1)[None]


def crop_sizes(w, h):
    wc = w + CTX_AMT * (w + h); hc = h + CTX_AMT * (w + h)
    s_z = np.sqrt(wc * hc)
    return s_z, s_z * (SEARCH / EXEMPLAR)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tmpl',   default=DEFAULT_TMPL)
    ap.add_argument('--sfeats', default=DEFAULT_SFEATS)
    ap.add_argument('--head',   default=DEFAULT_HEAD)
    ap.add_argument('--video',  required=True, help='Video path for the 100-frame loop')
    ap.add_argument('--frames', type=int, default=100)
    ap.add_argument('--bbox',   required=True, help='Initial target bbox as "x,y,w,h"')
    ap.add_argument('--aipu_cores', type=int, default=4)
    args = ap.parse_args()

    from axelera.runtime import Context
    ctx = Context()
    print('Loading 3 NPU models ...')
    tmpl   = AxModel(ctx, args.tmpl,   args.aipu_cores)
    sfeats = AxModel(ctx, args.sfeats, args.aipu_cores)
    head   = AxModel(ctx, args.head,   args.aipu_cores)
    print(f'  template        {len(tmpl.input_infos)}-in  / {len(tmpl.output_infos)}-out')
    print(f'  search_features {len(sfeats.input_infos)}-in  / {len(sfeats.output_infos)}-out')
    print(f'  final_head      {len(head.input_infos)}-in   / {len(head.output_infos)}-out')

    # ── DUMMY RUN ────────────────────────────────────────────────────────────
    print('\n=== DUMMY RUN (random inputs) ===')
    z = np.random.uniform(0, 255, (1, 3, EXEMPLAR, EXEMPLAR)).astype(np.float32)
    base_outs, t_t = tmpl.run([AxModel.quantize(z, tmpl.input_infos[0])])
    print(f'  template (NPU):        {t_t:.2f} ms')

    x = np.random.uniform(0, 255, (1, 3, SEARCH, SEARCH)).astype(np.float32)
    sp_outs, t_a = sfeats.run([AxModel.quantize(x, sfeats.input_infos[0])])
    print(f'  search_features (NPU): {t_a:.2f} ms')

    t0 = time.perf_counter()
    fused = np.concatenate([sp + b for sp, b in zip(sp_outs, base_outs)], axis=1).astype(np.float32)
    fused_q = AxModel.quantize(fused, head.input_infos[0])
    t_h = (time.perf_counter() - t0) * 1000

    head_outs, t_c = head.run([fused_q])
    print(f'  host  (+, concat, q):  {t_h:.2f} ms')
    print(f'  final_head (NPU):      {t_c:.2f} ms  -> cls {head_outs[0].shape}, loc {head_outs[1].shape}')
    total = t_a + t_h + t_c
    print(f'  PER-FRAME COMPUTE (A+host+C): {total:.2f} ms  ->  {1000./total:.2f} fps')

    # ── 100-FRAME BENCHMARK ─────────────────────────────────────────────────
    print(f'\n=== {args.frames}-FRAME BENCHMARK ===')
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f'cannot open video: {args.video}')
    ok, frame0 = cap.read()
    if not ok:
        raise SystemExit('cannot read first frame')

    x0, y0, w0, h0 = map(int, args.bbox.split(','))
    cx, cy = x0 + w0/2., y0 + h0/2.
    avg = np.mean(frame0, axis=(0, 1))

    s_z, s_x = crop_sizes(w0, h0)
    z_patch = get_subwindow(frame0, cx, cy, EXEMPLAR, int(s_z), avg)
    base_outs, t_t = tmpl.run([AxModel.quantize(to_nchw(z_patch), tmpl.input_infos[0])])
    print(f'  template init on frame 0: {t_t:.2f} ms (runs ONCE per target)')

    t_a_arr, t_h_arr, t_c_arr = [], [], []
    n = 0
    t_total_start = time.perf_counter()
    while n < args.frames:
        ok, frame = cap.read()
        if not ok: break
        x_patch = get_subwindow(frame, cx, cy, SEARCH, int(s_x), avg)
        sp_outs, t_a = sfeats.run([AxModel.quantize(to_nchw(x_patch), sfeats.input_infos[0])])
        tt0 = time.perf_counter()
        fused = np.concatenate([sp + b for sp, b in zip(sp_outs, base_outs)], axis=1).astype(np.float32)
        fused_q = AxModel.quantize(fused, head.input_infos[0])
        t_h = (time.perf_counter() - tt0) * 1000
        _, t_c = head.run([fused_q])
        t_a_arr.append(t_a); t_h_arr.append(t_h); t_c_arr.append(t_c)
        n += 1
    elapsed = time.perf_counter() - t_total_start
    cap.release()

    a = np.array(t_a_arr); h = np.array(t_h_arr); c = np.array(t_c_arr)
    print(f'  frames processed: {n}')
    print(f'  Stage A NPU search_features: mean={a.mean():.2f} ms  median={np.median(a):.2f} ms')
    print(f'  Stage B host add+concat+q:   mean={h.mean():.2f} ms  median={np.median(h):.2f} ms')
    print(f'  Stage C NPU final_head:      mean={c.mean():.2f} ms  median={np.median(c):.2f} ms')
    s = a.mean() + h.mean() + c.mean()
    print(f'  per-frame compute (A+B+C):   {s:.2f} ms')
    print(f'  total wall time: {elapsed:.2f} s')
    print(f'  -> Python FPS end-to-end (incl. read+crop): {n/elapsed:.2f}')
    print(f'  -> Compute-only FPS (A+B+C mean):           {1000./s:.2f}')


if __name__ == '__main__':
    main()
