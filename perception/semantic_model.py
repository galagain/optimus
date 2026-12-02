"""The SegFormer-B0 weights of the semantic view: where they are, and their download.

    python3 -m perception.semantic_model            download them (needs internet)
    python3 -m perception.semantic_model --check    only say whether they are in place

tools/install_semantic_model.py calls it too. For the Patrol, whose computers have no
internet, scripts/fetch_optimus_semantic.sh of its repository fetches the file on a PC
and the robot image is built with it.
"""
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen

import project

MODEL = project.ROOT / 'downloads' / 'segformer-b0-ade-int8.onnx'
# One revision of the repository, not its newest file: the fingerprint below is its own.
URL = ('https://huggingface.co/Xenova/segformer-b0-finetuned-ade-512-512/resolve/'
       'd3e5499fa8701ff0453ca940a8dfeae39b2f1504/onnx/model_quantized.onnx')
SHA256 = '9a98d6daf3d926869ab8cc4c2ed7374a2bc23b889bb7ca3b0915d15e3c4756bb'
DOWNLOAD_TIMEOUT_S = 60      # longest silence of the server before giving up


def fingerprint(path):
    """SHA-256 of a file, as hexadecimal text."""
    content = Path(path).read_bytes()
    return hashlib.sha256(content).hexdigest()


def installed():
    """True when the weights are in place and are the expected ones."""
    if not MODEL.is_file():
        return False
    return fingerprint(MODEL) == SHA256


def install():
    """Download the weights, unless they are already in place."""
    MODEL.parent.mkdir(exist_ok=True)
    if installed():
        return
    # Downloaded beside its final place, then renamed: a download that stops half-way
    # never leaves a file that looks complete.
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as directory:
        part = Path(directory) / MODEL.name
        with urlopen(URL, timeout=DOWNLOAD_TIMEOUT_S) as response:
            with part.open('wb') as output:
                shutil.copyfileobj(response, output)
        if fingerprint(part) != SHA256:
            raise ValueError('Empreinte SHA-256 du modèle incorrecte')
        part.replace(MODEL)


if __name__ == '__main__':
    if '--check' in sys.argv[1:]:
        if not installed():
            sys.exit(f'{MODEL} : absent, ou pas le fichier attendu')
    else:
        install()
    print(MODEL)
