"""On-demand RGB terrain segmentation. The semantic cloud stores XYZ + class ID.

SegFormer-B0 trained on ADE20K, quantised to 8 bits, run by onnxruntime on the
processor (perception/semantic_model.py says where the weights are). Its 150 classes
are grouped into those of CLASSES: the outdoor set, or the indoor one (use_classes).

Needs OpenCV and onnxruntime, not Pillow (the Patrol's robot image has OpenCV and no
Pillow): the image is shrunk by OpenCV, and the indexed PNG of the mask is written here
with zlib. One inference runs at a time in the whole program, whatever the number of
cameras and of pages that ask.
"""
import base64
import struct
import threading
from uuid import uuid4
import zlib

import numpy as np

from perception.camera import ColourMap, pixels
from perception.semantic_model import MODEL

# Output IDs, shared by the indexed PNG, the point cloud and the viewer legend.
# Each group lists the corresponding ADE20K training labels. Two groupings of the same
# 150 labels, chosen by the scene (`semantic_classes`): the network is the same.
OUTDOOR_CLASSES = (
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
# Inside a building: what a robot meets there. Outdoors, people fall into « Autre » and a
# glass balustrade, a door and a staircase into « Construction ».
INDOOR_CLASSES = (
    ('Autre', '#757984', ()),
    # floor, rug; and the grounds of outdoors, for a door left open
    ('Sol', '#bf885e', (3, 28, 6, 9, 11, 13, 29, 46, 52, 54, 91, 94)),
    # wall, building, house, column, skyscraper, hovel, tower
    ('Mur', '#c9c2d6', (0, 1, 25, 42, 48, 79, 84)),
    # ceiling, light, chandelier, sconce, sky, awning, canopy
    ('Plafond', '#8ccfe9', (5, 82, 85, 134, 2, 86, 106)),
    ('Porte', '#b4643c', (14, 58)),
    # windowpane, glass, mirror, blind
    ('Vitre', '#398bd0', (8, 147, 27, 63)),
    # railing, bannister, fence
    ('Garde-corps', '#e6c828', (38, 95, 32)),
    # stairs, stairway, step, escalator
    ('Escalier', '#c83cc8', (53, 59, 121, 96)),
    ('Personne', '#e63c3c', (12,)),
    # tables, seats, cabinets, shelves, counters, beds, kitchen and bathroom fittings
    ('Mobilier', '#26875a', (7, 10, 15, 19, 23, 24, 30, 31, 33, 35, 44, 45, 47, 50, 55, 56, 62,
                             64, 65, 69, 70, 71, 73, 75, 77, 88, 97, 99, 110)),
    # signboard, poster, screens, painting, bulletin board, trade name, clock, flag
    ('Écran et panneau', '#e6b753', (22, 43, 74, 89, 100, 123, 130, 141, 143, 144, 148, 149)),
    # what stands or lies around: box, bag, bin, plant, pot, lamp, pole, curtain...
    ('Objet', '#b5a2c6', (17, 18, 36, 39, 41, 57, 66, 67, 81, 87, 92, 93, 98, 108, 111, 112,
                          115, 119, 120, 125, 131, 132, 135, 137, 138, 139, 142, 146)),
    ('Véhicule', '#c46e69', (20, 76, 80, 83, 90, 102, 103, 116, 127)),
)
CLASS_SETS = dict(outdoor=OUTDOOR_CLASSES, indoor=INDOOR_CLASSES)
ADE_LABELS = 150


def use_classes(name):
    """Group the network's labels as the set `name` does ('outdoor' or 'indoor'): from now
    on the masks, the legend and the cloud use its classes. Called when a scene opens,
    before its cameras make their views."""
    global CLASSES, LABELS, LEGEND, PALETTE
    if name not in CLASS_SETS:
        raise ValueError(f"semantic_classes: '{name}' is neither 'outdoor' nor 'indoor'")
    CLASSES = CLASS_SETS[name]
    LABELS = np.zeros(ADE_LABELS, dtype=np.uint8)
    for i, (_, _, ade_ids) in enumerate(CLASSES):
        LABELS[list(ade_ids)] = i
    LEGEND = [dict(name=name, color=color) for name, color, _ in CLASSES]
    PALETTE = b''.join(bytes.fromhex(color[1:]) for _, color, _ in CLASSES)


use_classes('outdoor')

INPUT_SIZE = 512                 # the network takes a 512×512 image
INFERENCE_THREADS = 2            # cores given to one inference: the map keeps the others
# mean and deviation of the red, green and blue of ImageNet, which the network was trained with
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_DEVIATION = np.array([0.229, 0.224, 0.225], dtype=np.float32)
PNG_SIGNATURE = b'\x89PNG\r\n\x1a\n'
PNG_BITS = 8                     # one byte a pixel
PNG_PALETTE_COLOUR = 3           # colour type "index into the palette"

_model = None
_inference_lock = threading.Lock()


def load_model(onnxruntime):
    """The inference session, made at the first prediction. Called with the lock held."""
    global _model
    if _model is not None:
        return _model
    if not MODEL.is_file():
        raise RuntimeError('Modèle absent. Exécuter scripts/fetch_optimus_semantic.sh.')
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = INFERENCE_THREADS
    _model = onnxruntime.InferenceSession(str(MODEL), options,
                                          providers=['CPUExecutionProvider'])
    return _model


def network_input(cv2, rgb):
    """The image as the network takes it: 1×3×512×512 float32, normalised."""
    shrinks = rgb.shape[0] >= INPUT_SIZE and rgb.shape[1] >= INPUT_SIZE
    # INTER_AREA averages the pixels that fall into one, as Pillow's reduction does
    # upstream; it is meant for shrinking only.
    method = cv2.INTER_AREA if shrinks else cv2.INTER_LINEAR
    contiguous = np.ascontiguousarray(rgb)
    resized = cv2.resize(contiguous, (INPUT_SIZE, INPUT_SIZE), interpolation=method)
    values = resized.astype(np.float32) / 255
    values -= IMAGENET_MEAN
    values /= IMAGENET_DEVIATION
    channels_first = values.transpose(2, 0, 1)
    return np.ascontiguousarray(channels_first[None])


def predict(rgb):
    """Return the dense label mask at the decoder's resolution, in RGB image coordinates."""
    try:
        import cv2
        import onnxruntime
    except ImportError as error:
        raise RuntimeError('onnxruntime ou OpenCV absent du Python du serveur.') from error
    with _inference_lock:
        model = load_model(onnxruntime)
        tensor = network_input(cv2, rgb)
        input_name = model.get_inputs()[0].name
        logits, = model.run(None, {input_name: tensor})
    ade_labels = np.argmax(logits[0], axis=0)
    return LABELS[ade_labels]


def png_chunk(kind, data):
    """One chunk of a PNG file: length, kind, data, checksum of kind and data."""
    body = kind + data
    return struct.pack('>I', len(data)) + body + struct.pack('>I', zlib.crc32(body))


def encode_mask(mask):
    """The mask (H×W class IDs) as an indexed PNG with the colours of CLASSES, in base64."""
    height, width = mask.shape
    header = struct.pack('>IIBBBBB', width, height, PNG_BITS, PNG_PALETTE_COLOUR, 0, 0, 0)
    # every line of a PNG starts with the number of its filter: 0, the pixels as they are
    lines = np.zeros((height, width + 1), dtype=np.uint8)
    lines[:, 1:] = mask
    png = (PNG_SIGNATURE + png_chunk(b'IHDR', header) + png_chunk(b'PLTE', PALETTE)
           + png_chunk(b'IDAT', zlib.compress(lines.tobytes())) + png_chunk(b'IEND', b''))
    return base64.b64encode(png).decode('ascii')


class SemanticView:
    """Owned by one camera, replaced when its map resets. Only requests run inference."""
    def __init__(self):
        self.generation = uuid4().hex
        self.cloud = ColourMap()
        self.stamp = None
        self.mask = None
        self.png = None
        self.size = None         # (width, height) of the image the mask was made from
        self.present = []

    def render(self, frame, pair, since):
        """The mask of an image and the classes of the scan projected into it.

        frame: (stamp, frame name, image). pair: None, or what Camera.paint kept of the
        scan closest to that image. Returns (information for the page, cloud bytes): the
        cloud is empty when the page already has the revision `since`."""
        stamp, _, image = frame
        if stamp != self.stamp:
            rgb = pixels(image)
            self.mask = predict(rgb)
            self.png = encode_mask(self.mask)
            self.present = np.unique(self.mask).tolist()
            self.size = (rgb.shape[1], rgb.shape[0])
            self.stamp = stamp
        if pair is not None:
            self.label(pair)
        revision = f'{self.generation}-{self.cloud.version}'
        width, height = self.size
        info = dict(stamp=stamp, width=width, height=height, mask=self.png,
                    legend=LEGEND, present=self.present, revision=revision,
                    count=self.cloud.count)
        cloud = b''
        if revision != since:
            cloud = self.cloud.tobytes()
        return info, cloud

    def label(self, pair):
        """Give the points of a scan the class of the pixel they land on."""
        _, points, u, v, distance, size = pair
        if size != self.size:
            return       # projected for another image size than the one received
        width, height = size
        # Several returns can project onto one pixel. Label the closest surface.
        pixel = v * width + u
        order = np.lexsort((distance, pixel))
        nearest = order[np.r_[True, np.diff(pixel[order]) != 0]]
        mask_x = u[nearest] * self.mask.shape[1] // width
        mask_y = v[nearest] * self.mask.shape[0] // height
        self.cloud.add_values(points[nearest], self.mask[mask_y, mask_x], distance[nearest])
