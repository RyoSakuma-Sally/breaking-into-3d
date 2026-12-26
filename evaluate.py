"""Evaluation protocol of "Breaking into 3D" (VISAPP 2027).

Builds lifter inputs from the released evaluation windows and scores predictions
exactly as in the paper. Requires only NumPy.

  # 1) export 81-frame inputs for your lifter
  python evaluate.py export --data data/windows/gt3_windows.npz --out gt3_inputs.npz
  # 2) run your lifter on inputs['X'] -> predictions of shape (N, 81, 17, 3), saved as key 'pred'
  # 3) score
  python evaluate.py score --data data/windows/gt3_windows.npz --pred my_predictions.npz

Conventions (see README for details)
- Joints: the files store COCO-17; inputs and targets are converted to the 17 Human3.6M
  joints (0 pelvis, 1-3 right hip/knee/ankle, 4-6 left hip/knee/ankle, 7 spine, 8 thorax,
  9 nose, 10 head (midpoint of the eyes), 11-13 left shoulder/elbow/wrist, 14-16 right).
- Camera coordinates: x right, y down, z away from the camera.
- Input 2D: frames whose input 2D is unusable (fewer than 12 joints with confidence > 0.3)
  are linearly interpolated from the usable frames of the same 243-frame segment; each
  243-frame segment is then normalized by the centre and half the longer side s of the
  bounding box of all its joints; the confidence channel is fixed to 1; the segment is cut
  into three non-overlapping 81-frame windows.
  (Section 4.3 of the proceedings version says "within the 81-frame window"; corrected in
  the arXiv version. The interpolation uses the whole 243-frame segment, as implemented
  here. Reported numbers are unaffected.)
- Target: pelvis-relative reference 3D divided by s. Error of a frame:
  s * mean_j ||pred_j - target_j|| in body units (median RMS pelvis-to-joint distance of the
  take = 1). Front/back: share of the 16 non-pelvis joints whose depth relative to the
  pelvis has the correct sign.
- Inverted frame: in the reference, the nose is below both ankles (image y axis).
- Results are averaged over scored frames (valid), separately for inverted and
  non-inverted frames.
"""
import argparse
import numpy as np

WIN = 81


def coco_to_h36m(c):
    """(T, 17, D) COCO-17 -> (T, 17, D) Human3.6M-17."""
    h = np.zeros(c.shape, dtype=np.float64)
    pelvis = (c[:, 11] + c[:, 12]) / 2.0
    thorax = (c[:, 5] + c[:, 6]) / 2.0
    h[:, 0] = pelvis
    h[:, 1], h[:, 2], h[:, 3] = c[:, 12], c[:, 14], c[:, 16]
    h[:, 4], h[:, 5], h[:, 6] = c[:, 11], c[:, 13], c[:, 15]
    h[:, 7] = (pelvis + thorax) / 2.0
    h[:, 8] = thorax
    h[:, 9] = c[:, 0]
    h[:, 10] = (c[:, 1] + c[:, 2]) / 2.0
    h[:, 11], h[:, 12], h[:, 13] = c[:, 5], c[:, 7], c[:, 9]
    h[:, 14], h[:, 15], h[:, 16] = c[:, 6], c[:, 8], c[:, 10]
    return h


def crop_scale(h2):
    """Normalize a (T, 17, 2) segment by its bounding box (one scale s per segment)."""
    flat = h2.reshape(-1, 2)
    lo, hi = flat.min(0), flat.max(0)
    s = float((hi - lo).max()) / 2.0 + 1e-8
    c = (hi + lo) / 2.0
    return (h2 - c) / s, s


def fill_unusable(h2, usable):
    """Linearly interpolate unusable frames from the usable frames of the same segment."""
    v = np.asarray(usable).astype(bool)
    if v.all() or v.sum() < 2:
        return h2
    t = np.arange(len(h2))
    out = np.array(h2, copy=True)
    for j in range(h2.shape[1]):
        for c in range(h2.shape[2]):
            out[~v, j, c] = np.interp(t[~v], t[v], h2[v, j, c])
    return out


def make_inputs(path):
    """Return lifter inputs, targets, scales, masks and provenance of the 81-frame windows."""
    d = np.load(path, allow_pickle=False)
    K2, K3, V, U = d['kp2d'], d['kp3d'], d['valid'].astype(bool), d['input_usable'].astype(bool)
    X, Y, S, VAL, src = [], [], [], [], []
    for i in range(len(K2)):
        h2 = fill_unusable(coco_to_h36m(K2[i].astype(np.float64)), U[i])
        h3 = coco_to_h36m(K3[i].astype(np.float64))
        n2, s = crop_scale(h2)
        n3 = (h3 - h3[:, :1]) / s
        inp = np.concatenate([n2, np.ones((*n2.shape[:2], 1))], -1)
        for st in range(0, len(inp) - WIN + 1, WIN):
            X.append(inp[st:st + WIN]); Y.append(n3[st:st + WIN]); S.append(s)
            VAL.append(V[i][st:st + WIN]); src.append((i, st))
    X = np.asarray(X, np.float32); Y = np.asarray(Y, np.float32)
    S = np.asarray(S, np.float64); VAL = np.asarray(VAL, bool)
    Yd = Y.astype(np.float64)
    INV = (Yd[:, :, 9, 1] > np.maximum(Yd[:, :, 3, 1], Yd[:, :, 6, 1])) & VAL
    i_src = np.array([i for i, _ in src]); st = np.array([s_ for _, s_ in src])
    return dict(X=X, Y=Y, scale=S, valid=VAL, inverted=INV, take=d['take'][i_src],
                camera=d['camera'][i_src], first_frame=d['start'][i_src] + st)


def score(pred, data):
    """Per-frame error (body units) and front/back accuracy (0-1) for all windows."""
    P = np.asarray(pred, np.float64)
    assert P.shape == data['Y'].shape, f'pred must have shape {data["Y"].shape}'
    P = P - P[:, :, :1]
    Yd = data['Y'].astype(np.float64); Yd = Yd - Yd[:, :, :1]
    err = np.linalg.norm(P - Yd, axis=-1).mean(-1) * data['scale'][:, None]
    fb = (np.sign(P[:, :, 1:, 2]) == np.sign(Yd[:, :, 1:, 2])).mean(-1)
    return err, fb


def summarize(err, fb, data):
    inv, val = data['inverted'], data['valid']
    up = val & ~inv
    return {'inverted_error': float(err[inv].mean()), 'inverted_front_back_%': 100 * float(fb[inv].mean()),
            'non_inverted_error': float(err[up].mean()), 'non_inverted_front_back_%': 100 * float(fb[up].mean()),
            'n_inverted': int(inv.sum()), 'n_non_inverted': int(up.sum())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export'); e.add_argument('--data', required=True); e.add_argument('--out', required=True)
    s = sub.add_parser('score'); s.add_argument('--data', required=True); s.add_argument('--pred', required=True)
    a = ap.parse_args()
    data = make_inputs(a.data)
    if a.cmd == 'export':
        np.savez_compressed(a.out, X=data['X'], valid=data['valid'], inverted=data['inverted'],
                            take=data['take'], camera=data['camera'], first_frame=data['first_frame'])
        print(f'{len(data["X"])} windows of {WIN} frames -> {a.out}')
    else:
        err, fb = score(np.load(a.pred)['pred'], data)
        for k, v in summarize(err, fb, data).items():
            print(f'{k}: {v:.3f}' if isinstance(v, float) else f'{k}: {v}')


if __name__ == '__main__':
    main()
