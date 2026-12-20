"""Multilingual question-passage scoring with a local, quantized cross-encoder."""
from pakdoc import Encoder


class Scorer:
    def __init__(self):
        self.encoder = Encoder("reranker")

    def scores(self, question, texts):
        values = []
        for i in range(0, len(texts), 6):
            logits, _ = self.encoder.forward([(question, text) for text in texts[i:i+6]])
            values.extend(float(v) for v in logits.reshape(-1))
        assert len(values) == len(texts)
        return values
