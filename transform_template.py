"""axcompile calibration transform for template_encoder_opset17.onnx (127x127).

Returns BGR float32 CHW [0, 255] -- matches the pysot get_subwindow that the
runtime feeds at inference (no /255, no ImageNet normalization).  This keeps
the int8 quantization scales aligned with what the AIPU will actually see.

Also patches a few axcompile internals (cloudpickle for the calibration
subprocess; module self-registration in sys.modules) -- these workarounds
are inherited from the existing arquimea transforms and verified on
Voyager SDK 1.6.
"""
import numpy as np
import cv2
import torch


def get_preprocess_transform(image) -> torch.Tensor:
    from PIL import Image as _PILImage
    if isinstance(image, _PILImage.Image):
        img = np.array(image.convert('RGB'))[:, :, ::-1].copy()
    elif hasattr(image, 'numpy'):
        img = np.array(image.numpy())
    else:
        img = np.asarray(image).copy()

    h, w = img.shape[:2]
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    img = img[y0:y0 + side, x0:x0 + side]
    img = cv2.resize(img, (127, 127), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(img.copy()).permute(2, 0, 1).float()


# ── Fix 1: register module in sys.modules so pickle can find this function ──
import sys as _sys, types as _types
if 'transform_template' not in _sys.modules:
    _m = _types.ModuleType('transform_template')
    _m.__dict__.update(globals())
    _sys.modules['transform_template'] = _m

# ── Fix 2: replace ForkingPickler with CloudPickler subclass ──
try:
    import pickle as _pickle
    import cloudpickle as _cp
    import multiprocessing as _mp
    from multiprocessing import reduction as _mpr, queues as _mpq
    if not getattr(_pickle, '_cp_patched', False):
        _pickle.dumps = _cp.dumps
        _pickle.dump  = _cp.dump
        _OrigFP = _mpr.ForkingPickler
        class _CPForkingPickler(_cp.CloudPickler):
            _extra_reducers = _OrigFP._extra_reducers
            _copyreg_dispatch_table = _OrigFP._copyreg_dispatch_table
        _mpr.ForkingPickler                 = _CPForkingPickler
        _mpq.ForkingPickler                 = _CPForkingPickler
        _mpr.AbstractReducer.ForkingPickler = _CPForkingPickler
        if hasattr(_mp, 'reduction'):
            _mp.reduction.ForkingPickler    = _CPForkingPickler
        _pickle._cp_patched = True
except Exception:
    pass
