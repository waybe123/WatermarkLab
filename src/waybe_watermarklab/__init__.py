"""Experimental image and text marks. Integrity checks use separate signatures."""

import hashlib
import hmac
import json
import math
import zlib
from datetime import datetime, timezone

import numpy as np
import pywt
import torch
from cryptography.exceptions import InvalidSignature
from scipy.fft import dctn, idctn
from torch import nn
from torch.nn import functional as F


def canonical(manifest):
    return json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def sign(data: bytes, private, model: str):
    body = dict(
        sha256=hashlib.sha256(data).hexdigest(),
        model=model,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    return dict(body=body, signature=private.sign(canonical(body)).hex())


def verify(data, public, manifest):
    try:
        body = manifest["body"]
        public.verify(bytes.fromhex(manifest["signature"]), canonical(body))
        return hmac.compare_digest(body["sha256"], hashlib.sha256(data).hexdigest())
    except (InvalidSignature, KeyError, TypeError, ValueError):
        return False


def domain(image, method):
    if (
        image.ndim != 2
        or image.dtype != np.uint8
        or min(image.shape) < 16
        or max(image.shape) > 2048
        or any(s % 2 for s in image.shape)
    ):
        raise ValueError("Use even grayscale uint8 dimensions 16–2048")
    x = image.astype(float)
    if method == "dct":
        a = dctn(x, norm="ortho")
        return a, lambda: idctn(a, norm="ortho")
    if method == "dwt":
        a, details = pywt.dwt2(x, "haar")
        return a, lambda: pywt.idwt2((a, details), "haar")
    if method not in ("lsb", "spatial"):
        raise ValueError(method)
    return x, lambda: x


def indices(array, n, key, method):
    if not key or not 1 <= n <= 1024:
        raise ValueError("Supply a key and 1–1024 bytes")
    seed = int.from_bytes(hmac.digest(key, method.encode(), "sha256"), "big")
    count = (n + 4) * 24
    if count > array.size:
        raise ValueError("Insufficient capacity")
    return np.unravel_index(
        np.random.default_rng(seed).choice(array.size, count, replace=False),
        array.shape,
    )


def embed(image: np.ndarray, payload: bytes, key: bytes, method="dct", strength=16):
    if not 2 <= strength <= 64:
        raise ValueError()
    a, reconstruct = domain(image, method)
    idx = indices(a, len(payload), key, method)
    raw = payload + zlib.crc32(payload).to_bytes(4, "big")
    bits = np.unpackbits(np.frombuffer(raw, np.uint8)).repeat(3).astype(float)
    if method == "lsb":
        a[idx] = 2 * np.floor(a[idx] / 2) + bits
    else:
        q = np.round((a[idx] / strength - bits) / 2) * 2 + bits
        if method == "spatial":
            q = np.where(q < 0, q + 2, q)
            q = np.where(q * strength > 255, q - 2, q)
        a[idx] = q * strength
    return np.clip(np.rint(reconstruct()), 0, 255).astype("uint8")


def extract(image, n, key, method="dct", strength=16):
    if not 2 <= strength <= 64:
        raise ValueError()
    a, _ = domain(image, method)
    x = a[indices(a, n, key, method)]
    votes = (
        (np.rint(x / (1 if method == "lsb" else strength)).astype(int) % 2)
        .reshape(-1, 3)
        .sum(1)
    )
    raw = np.packbits(votes >= 2).tobytes()
    return dict(
        payload=raw[:-4].hex(),
        checksum=zlib.crc32(raw[:-4]) == int.from_bytes(raw[-4:], "big"),
        agreement=float(np.maximum(votes, 3 - votes).mean() / 3),
    )


class Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 12, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(12, 1, 3, padding=1),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.SiLU(), nn.Conv2d(16, 1, 3, padding=1)
        )

    def forward(self, x, bits, strength=0.08):
        planes = F.interpolate(
            bits.reshape(-1, 1, 4, 4) * 2 - 1, size=x.shape[-2:], mode="nearest"
        )
        return (x + strength * self.encoder(torch.cat([x, planes], 1))).clamp(0, 1)

    def detect(self, x):
        return F.adaptive_avg_pool2d(self.decoder(x), (4, 4)).flatten(1)


def images(n, seed, device="cpu"):
    g = torch.Generator(device=device).manual_seed(seed)
    x = F.interpolate(
        torch.rand(n, 1, 6, 6, generator=g, device=device),
        size=32,
        mode="bilinear",
        align_corners=False,
    )
    return 0.15 + 0.7 * x, torch.randint(2, (n, 16), generator=g, device=device).float()


def train(device="cpu", steps=240):
    if not 1 <= steps <= 1000:
        raise ValueError()
    torch.manual_seed(42)
    net = Codec().to(device)
    opt = torch.optim.Adam(net.parameters(), 0.008)
    losses = []
    for i in range(steps):
        x, b = images(24, i + 100, device)
        y = net(x, b)
        aug = y + 0.01 * torch.randn_like(y)
        if i % 2:
            aug = F.avg_pool2d(aug, 3, 1, 1, count_include_pad=False)
        loss = (
            F.binary_cross_entropy_with_logits(net.detect(aug), b)
            + 2 * (x - y).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return net.eval(), losses


TEXT = """the garden opens at sunrise and the river flows slowly past the trees
a small bird rests by the river and a quiet breeze moves through the garden
the morning light touches the hill while the clouds cross the blue sky
a traveler follows the path through the trees to the quiet village
the sky turns gold as the sun falls and the garden grows quiet"""


class Bigram:
    def __init__(self, corpus=TEXT):
        words = corpus.split()
        self.vocab = sorted(set(words))
        if not 4 <= len(self.vocab) <= 2048:
            raise ValueError()
        self.ids = {s: i for i, s in enumerate(self.vocab)}
        self.counts = np.full((len(self.ids), len(self.ids)), 0.015)
        for a, b in zip(words[:-1], words[1:], strict=True):
            self.counts[self.ids[a], self.ids[b]] += 1

    def green(self, key, prev):
        seed = int.from_bytes(hmac.digest(key, prev.encode(), "sha256"), "big")
        mask = np.zeros(len(self.ids))
        mask[np.random.default_rng(seed).permutation(len(mask))[: len(mask) // 2]] = 1
        return mask

    def generate(self, key, n=120, bias=2.0, seed=42):
        if not 2 <= n <= 4096 or not 0 <= bias <= 8 or not key:
            raise ValueError()
        rng = np.random.default_rng(seed)
        result = ["the" if "the" in self.ids else self.vocab[0]]
        for _ in range(n - 1):
            s = result[-1]
            w = self.counts[self.ids[s]] * np.exp(bias * self.green(key, s))
            result.append(self.vocab[rng.choice(len(w), p=w / w.sum())])
        return " ".join(result)

    def detect(self, key, text):
        words = text.split()[:4096]
        hits = [
            self.green(key, a)[self.ids[b]]
            for a, b in zip(words[:-1], words[1:], strict=True)
            if b in self.ids
        ]
        p = (len(self.ids) // 2) / len(self.ids)
        n = len(hits)
        return dict(
            z=float((sum(hits) - p * n) / math.sqrt(max(n, 1) * p * (1 - p))),
            tokens=n,
            short=n < 60,
        )
