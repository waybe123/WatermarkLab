from waybe_watermarklab import Bigram

lm = Bigram()
text = lm.generate(b"demo")
print(text, lm.detect(b"demo", text))
