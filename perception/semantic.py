"""On-demand RGB terrain segmentation. The semantic cloud stores XYZ + class ID."""
import base64
import io
import threading
from uuid import uuid4

import numpy as np

from perception.camera import ColourMap
from tools.install_semantic_model import MODEL

# Output IDs, shared by the indexed PNG, the point cloud and the viewer legend.
# Each group lists the corresponding ADE20K training labels.
CLASSES = (
    ('Autre', '#757984', ()),
    ('Sol', '#bf885e', (3, 13, 46, 94)),
    ('Herbe', '#a8cf59', (9, 29)),
    ('Arbre', '#26875a', (4, 72)),
    ('Plante', '#68ad83', (17, 66)),
    ('Roche et relief', '#b5a2c6', (16, 34, 68)),
    ('Chemin et route', '#e6b753', (6, 11, 52, 91)),
    ('Eau', '#398bd0', (21, 26, 60, 113, 128)),
    ('Construction', '#c46e69', (0, 1, 25, 32, 48, 53, 59, 61)),
    ('Ciel', '#8ccfe9', (2,)),
)
LABELS = np.zeros(150, dtype=np.uint8)
for i, (_, _, ade_ids) in enumerate(CLASSES):
    LABELS[list(ade_ids)] = i
LEGEND = [dict(name=name, color=color) for name, color, _ in CLASSES]
PALETTE = b''.join(bytes.fromhex(color[1:]) for _, color, _ in CLASSES)
_model = None
_model_lock = threading.Lock()


def predict(rgb):
    """Return the dense label mask at the decoder's resolution, in RGB image coordinates."""
    global _model
    try:
        import onnxruntime as ort
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError('Installer onnxruntime et Pillow dans le Python du serveur.') from exc
    with _model_lock:
        if _model is None:
            if not MODEL.is_file():
                raise RuntimeError('Modèle absent. Exécuter python tools/install_semantic_model.py.')
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            _model = ort.InferenceSession(str(MODEL), options, providers=['CPUExecutionProvider'])
    resized = Image.fromarray(rgb).resize((512, 512), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255
    pixels -= np.array([0.485, 0.456, 0.406], dtype=np.float32)
    pixels /= np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None])
    logits, = _model.run(None, {_model.get_inputs()[0].name: tensor})
    return LABELS[np.argmax(logits[0], axis=0)]


def encode_mask(mask):
    from PIL import Image
    image = Image.fromarray(mask)
    image.putpalette(PALETTE)
    output = io.BytesIO()
    image.save(output, format='PNG')
    return base64.b64encode(output.getvalue()).decode('ascii')


class SemanticView:
    """Owned by one camera, replaced when its map resets. Only requests run inference."""
    def __init__(self):
        self.generation = uuid4().hex
        self.cloud = ColourMap()
        self.stamp = None
        self.mask = None
        self.png = None
        self.present = []

    def render(self, frame, pair, since):
        stamp, _, rgb = frame
        if stamp != self.stamp:
            self.mask = predict(rgb)
            self.png = encode_mask(self.mask)
            self.present = np.unique(self.mask).tolist()
            self.stamp = stamp
        if pair is not None:
            _, points, u, v, distance = pair
            # Several returns can project onto one pixel. Label the closest surface.
            pixel = v * rgb.shape[1] + u
            order = np.lexsort((distance, pixel))
            nearest = order[np.r_[True, np.diff(pixel[order]) != 0]]
            mx = u[nearest] * self.mask.shape[1] // rgb.shape[1]
            my = v[nearest] * self.mask.shape[0] // rgb.shape[0]
            self.cloud.add_values(points[nearest], self.mask[my, mx], distance[nearest])
        revision = f'{self.generation}-{self.cloud.version}'
        info = dict(stamp=stamp, width=rgb.shape[1], height=rgb.shape[0], mask=self.png,
                    legend=LEGEND, present=self.present, revision=revision, count=self.cloud.count)
        return info, self.cloud.tobytes() if revision != since else b''
