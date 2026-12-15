# WatermarkLab

Local experiments in image payload recovery, token sampling and signed content manifests.

## Install

Tested locally on Windows 11 and Python 3.12.9.

```sh
python -m pip install https://github.com/waybe123/WatermarkLab/releases/download/v1.0.0/waybe_watermarklab-1.0.0-py3-none-any.whl
watermarklab --help
watermarklab benchmark
```

## Quick start

The distribution is waybe-watermarklab. The CLI is watermarklab. Use only original or licensed material. The demo key is public by default. Set WATERMARK_KEY locally to study a different partition.

```sh
watermarklab embed-image --file input.png --output marked.png --method dct --payload LAB
watermarklab detect-image --file marked.png --size 3 --method dct
watermarklab train
watermarklab generate-text --tokens 120
watermarklab detect-text --file sample.txt
watermarklab evaluate
```

```python
from waybe_watermarklab import Bigram
lm = Bigram()
text = lm.generate(b"demo")
print(lm.detect(b"demo", text))
```

## Measured experiments

Original synthetic 64×64 grayscale textures. Seed 42. Three-byte payload plus CRC32 and triple repetition. Sixteen clean calibration images and 32 independent test images. Image detection uses vote agreement plus a checksum bonus, with the threshold above all calibration negatives. A statistical detection can still fail its checksum.

| Method | Clean BER | JPEG 90 BER | PSNR dB | False positive |
|---|---:|---:|---:|---:|
| LSB | 0 | .4870 | 65.05 | 0 |
| Spatial | 0 | .0026 | 42.69 | 0 |
| DCT | 0 | .0130 | 42.60 | .094 |
| Haar DWT | 0 | 0 | 42.67 | .063 |

The separate 16-bit neural codec trained for 240 steps on generated 32×32 smooth images with noise and blur. On CUDA its BER was .216 at 21.99 dB. It is unsuitable for reliable transmission. CPU and GPU samples differ because their random generators differ. The report includes resize, crop, brightness and PNG tests.

A locally fitted smoothed bigram model generated 120-token samples using an original short English corpus. Forty unmarked validation samples calibrated a 95th-percentile threshold. Fifty independent samples per condition yielded recall 1.0 and false positive rate .08. Repeated transitions violate independence. This tiny synthetic benchmark cannot determine authorship.

## Signed manifests

The sign command expects a private 32-byte Ed25519 seed as hex in ED25519_SEED_HEX. Supply it through an appropriate secret manager. Never include it in an argument, repository or report. `watermarklab sign --file input.png --manifest record.json --model local` prints the public key as hex. Use a trusted public key file with `watermarklab verify --file input.png --manifest record.json --public public.txt`. Verification rejected altered metadata. Authenticity depends on trusted key ownership. Embedded marks alone provide no cryptographic proof.

[API reference](docs/API.md) · [Runnable example](examples/demo.py) · [Benchmark report](results/report.json)

Run pytest and Ruff in a source checkout with development tools installed. MIT code. Dependencies retain their upstream licenses.

