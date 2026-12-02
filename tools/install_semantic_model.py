"""Download the pinned SegFormer ONNX weights for the optional semantic view."""
import hashlib
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

MODEL = Path(__file__).resolve().parents[1] / 'downloads' / 'segformer-b0-ade-int8.onnx'
URL = ('https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/'
       'd3e5499fa8701ff0453ca940a8dfeae39b2f1504/onnx/model_quantized.onnx')
SHA256 = '9a98d6daf3d926869ab8cc4c2ed7374a2bc23b889bb7ca3b0915d15e3c4756bb'


def install():
    MODEL.parent.mkdir(exist_ok=True)
    if MODEL.exists() and hashlib.sha256(MODEL.read_bytes()).hexdigest() == SHA256:
        return
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as directory:
        part = Path(directory) / MODEL.name
        with urlopen(URL, timeout=60) as response, part.open('wb') as output:
            shutil.copyfileobj(response, output)
        if hashlib.sha256(part.read_bytes()).hexdigest() != SHA256:
            raise ValueError('Empreinte SHA-256 du modèle incorrecte')
        part.replace(MODEL)


if __name__ == '__main__':
    install()
    print(MODEL)
