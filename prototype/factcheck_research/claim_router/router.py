"""Frozen MiniLM and a small NumPy classifier. No external inference API."""
from pathlib import Path
from functools import lru_cache
import hashlib
import urllib.request
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
LABELS = ['rule', 'compound', 'text']
HF = 'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/'


def asset(folder, name, url, sha):
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.part')
        urllib.request.urlretrieve(url, tmp)
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != sha:
            raise ValueError(f'Bad download: {name}')
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha:
        raise ValueError(f'Unexpected checksum: {path}')
    return path


@lru_cache(maxsize=1)
def encoder(folder):
    tok = Tokenizer.from_file(str(asset(folder, 'tokenizer.json', HF+'tokenizer.json',
        'be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037')))
    if hasattr(tok, "enable_padding"):
        tok.enable_truncation(max_length=256)
        tok.enable_padding()
    else:
        tok.truncation = type(tok.truncation)(max_length=256)
        tok.padding = type(tok.padding)()
        tok = tok.compile()
    model = asset(folder, 'model.onnx', HF+'onnx/model.onnx',
        '6fd5d72fe4589f189f8ebc006442dbb529bb7ce38f8082112682524616046452')
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), opts, providers=['CPUExecutionProvider'])
    return tok, session


def encode(texts, folder):
    tok, session = encoder(folder)
    vectors = []
    for i in range(0, len(texts), 16):
        batch = tok.encode_batch(texts[i:i+16])
        mask = np.array([b.attention_mask for b in batch], dtype=np.int64)
        states = session.run(None, dict(input_ids=np.array([b.ids for b in batch], dtype=np.int64),
            attention_mask=mask, token_type_ids=np.zeros_like(mask)))[0]
        pooled = (states * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)
        vectors.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.vstack(vectors)


def forward(x, params):
    w, b, v, c = params
    h = np.maximum(0, x @ w + b)
    z = h @ v + c
    p = np.exp(z - z.max(1, keepdims=True))
    return p / p.sum(1, keepdims=True), h


def classifier(folder=None):
    """Reusable inference closure for unseen English claims."""
    folder = folder or ROOT/'.cache/encoder'
    encoder(folder)
    with np.load(RESULTS/'mlp.npz', allow_pickle=False) as data:
        params = [data[f'arr_{i}'] for i in range(4)]

    def classify(text):
        scores = forward(encode([' '.join(text.split())], folder), params)[0][0]
        return LABELS[int(scores.argmax())]

    return classify
