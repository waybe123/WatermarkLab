import argparse
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import psutil
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from PIL import Image, ImageEnhance
from skimage.metrics import structural_similarity
from sklearn.metrics import precision_score, recall_score, roc_auc_score

from . import Bigram, embed, extract, images, sign, train, verify


def transforms(x):
    im = Image.fromarray(x)
    out = {
        "clean": im,
        "resize": im.resize((48, 48)).resize(im.size),
        "crop": im.crop((1, 1, 63, 63)).resize(im.size),
        "brightness": ImageEnhance.Brightness(im).enhance(1.04),
    }
    for fmt in ["JPEG", "PNG"]:
        buf = io.BytesIO()
        im.save(buf, format=fmt, quality=90)
        buf.seek(0)
        out[fmt] = Image.open(buf).copy()
    return {k: np.asarray(v) for k, v in out.items()}


def scores(negative, positive, limit):
    y = np.r_[np.zeros(len(negative)), np.ones(len(positive))]
    p = np.r_[negative, positive]
    return dict(
        precision=float(precision_score(y, p >= limit, zero_division=0)),
        recall=float(recall_score(y, p >= limit)),
        fpr=float(np.mean(np.array(negative) >= limit)),
        auc=float(roc_auc_score(y, p)),
        limit=float(limit),
    )


def benchmark(root):
    torch.set_num_threads(2)
    key = b"public-experiment"
    data = b"LAB"
    rng = np.random.default_rng(42)
    x = rng.integers(30, 225, (48, 64, 64), dtype=np.uint8)
    result = {}
    for method in ["lsb", "spatial", "dct", "dwt"]:

        def score(im, method=method):
            r = extract(im, len(data), key, method)
            return r["agreement"] + int(r["checksum"])

        limit = max(score(im) for im in x[:16]) + 1e-6
        neg = [score(im) for im in x[16:]]
        pos = []
        errors = {}
        psnr = []
        ssim = []
        times = []
        for im in x[16:]:
            mark = embed(im, data, key, method)
            start = time.perf_counter()
            pos.append(score(mark))
            times.append((time.perf_counter() - start) * 1000)
            psnr.append(
                10
                * np.log10(255**2 / max(1e-12, np.mean((im.astype(float) - mark) ** 2)))
            )
            ssim.append(structural_similarity(im, mark, data_range=255))
            for name, variant in transforms(mark).items():
                recovered = bytes.fromhex(
                    extract(variant, len(data), key, method)["payload"]
                )
                errors.setdefault(name, []).append(
                    sum(
                        (a ^ b).bit_count()
                        for a, b in zip(data, recovered, strict=True)
                    )
                    / 24
                )
        result[method] = dict(
            ber={k: float(np.mean(v)) for k, v in errors.items()},
            psnr=float(np.mean(psnr)),
            ssim=float(np.mean(ssim)),
            median_ms=float(np.median(times)),
            **scores(neg, pos, limit),
        )
    net, loss = train("cuda" if torch.cuda.is_available() else "cpu")
    torch.save(net.state_dict(), root / "codec.pt")
    with torch.no_grad():
        for dev in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            net.to(dev)
            x, b = images(64, 900, dev)
            times = []
            for _ in range(12):
                start = time.perf_counter()
                y = net(x, b)
                z = net.detect(y)
                if dev == "cuda":
                    torch.cuda.synchronize()
                times.append(1000 * (time.perf_counter() - start))
            result[dev] = dict(
                neural_ber=float(((z > 0) != b).float().mean()),
                psnr=float(-10 * torch.log10((y - x).square().mean())),
                loss=loss[-1],
                batch_ms=float(np.median(times[2:])),
            )
    lm = Bigram()

    def sample(seed, bias):
        return lm.generate(key, 120, bias, seed)

    def detect(text):
        return lm.detect(key, text)["z"]

    limit = np.quantile([detect(sample(i, 0)) for i in range(40)], 0.95)
    vals = []
    for bias in [0, 2]:
        start = time.perf_counter()
        vals.append([sample(i, bias) for i in range(100, 150)])
        result["generation_ms_" + str(bias)] = 1000 * (time.perf_counter() - start) / 50
    clean, marked = vals
    result["text"] = scores(list(map(detect, clean)), list(map(detect, marked)), limit)
    result["text"].update(
        truncated_recall=float(
            np.mean([detect(" ".join(t.split()[:70])) >= limit for t in marked])
        ),
        edited_recall=float(
            np.mean([detect(t.replace("garden", "park")) >= limit for t in marked])
        ),
        example=marked[0],
    )
    private = Ed25519PrivateKey.generate()
    public = private.public_key()
    manifest = sign(data, private, "demo")
    start = time.perf_counter()
    assert all(verify(data, public, manifest) for _ in range(100))
    result["verify_ms"] = (time.perf_counter() - start) * 10
    manifest["body"]["model"] = "changed"
    result["tamper_rejected"] = not verify(data, public, manifest)
    result["peak_ram"] = getattr(psutil.Process().memory_info(), "peak_wset", None)
    result["peak_cuda"] = (
        torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    )
    (root / "report.json").write_text(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices="embed-image detect-image train generate-text detect-text sign verify evaluate benchmark".split(),
    )
    p.add_argument("--file", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--method", choices=["dct", "dwt", "lsb", "spatial"], default="dct")
    p.add_argument("--payload", default="LAB")
    p.add_argument("--size", type=int, default=3)
    p.add_argument("--strength", type=int, default=16)
    p.add_argument("--bias", type=float, default=2)
    p.add_argument("--tokens", type=int, default=120)
    p.add_argument("--model", default="local")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--public", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    root = Path("results")
    root.mkdir(exist_ok=True)
    key = os.environ.get("WATERMARK_KEY", "public-experiment").encode()
    if a.action in ("evaluate", "benchmark"):
        return benchmark(root)
    if a.action == "train":
        net, loss = train(a.device)
        torch.save(net.state_dict(), root / "codec.pt")
        print(loss[-1])
    elif a.action == "generate-text":
        print(Bigram().generate(key, a.tokens, a.bias))
    elif a.action == "detect-text":
        print(Bigram().detect(key, a.file.read_text(encoding="utf8")))
    elif a.action == "sign":
        private = Ed25519PrivateKey.from_private_bytes(
            bytes.fromhex(os.environ["ED25519_SEED_HEX"])
        )
        body = sign(a.file.read_bytes(), private, a.model)
        with a.manifest.open("x") as f:
            json.dump(body, f)
        print(private.public_key().public_bytes_raw().hex())
    elif a.action == "verify":
        valid = verify(
            a.file.read_bytes(),
            Ed25519PublicKey.from_public_bytes(
                bytes.fromhex(a.public.read_text().strip())
            ),
            json.loads(a.manifest.read_text()),
        )
        print(valid)
        if not valid:
            raise SystemExit(1)
    else:
        x = np.array(Image.open(a.file).convert("L"))
        if a.action == "embed-image":
            with a.output.open("xb") as f:
                Image.fromarray(
                    embed(x, a.payload.encode(), key, a.method, a.strength)
                ).save(f, format="PNG")
        else:
            print(extract(x, a.size, key, a.method, a.strength))


if __name__ == "__main__":
    main()
