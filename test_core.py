import numpy as np
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

import waybe_watermarklab as w


@pytest.mark.parametrize("method", ["lsb", "spatial", "dct", "dwt"])
def test_recovery(method):
    x = np.full((64, 64), 128, np.uint8)
    y = w.embed(x, b"test", b"key", method)
    assert w.extract(y, 4, b"key", method)["checksum"]
    assert not w.extract(y, 4, b"other", method)["checksum"]


def test_manifest():
    k = Ed25519PrivateKey.generate()
    m = w.sign(b"original", k, "m")
    assert w.verify(b"original", k.public_key(), m)
    assert not w.verify(b"changed", k.public_key(), m)
    m["body"]["timestamp"] = "false"
    assert not w.verify(b"original", k.public_key(), m)


def test_text():
    lm = w.Bigram()
    assert lm.detect(b"x", lm.generate(b"x", 15))["short"]


def test_neural():
    net, loss = w.train(steps=2)
    x, b = w.images(2, 1)
    assert net.detect(net(x, b)).shape == b.shape
