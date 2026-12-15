# API
embed(image,payload,key,method,strength) returns a grayscale uint8 image. Dimensions must be even and 16–2048. Payload capacity is floor(domain size / 24) minus four bytes, capped at 1024. extract(image,n,key,method,strength) returns hex payload, CRC result and majority agreement. Methods are lsb, spatial, dct and dwt. Positions derive from keyed HMAC and NumPy sampling. This is experimental, without encryption.

Codec.forward(x,bits,strength) adds a learned residual and Codec.detect(x) returns logits. train returns an evaluation-mode network and losses. Bigram(corpus) fits local token transition counts. generate(key,n,bias,seed) biases a keyed token subset. detect(key,text) returns a heuristic z-score and short-input flag below 60 usable transitions.

sign(data,private,model) signs canonical compact JSON containing a SHA256 hash, UTC timestamp and model identifier with cryptography Ed25519. verify(data,public,manifest) compares content and validates the signature. Timestamps are self-declared. The benchmark creates a temporary in-memory signing key only.
