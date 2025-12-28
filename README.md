# Cross-Modal Perception-to-Feedback Control

Transformer-based cross-modal perception-to-feedback control system.

The project studies tri-directional multi-head cross-attention for fusing
vision, signal (haptic), and text representations, and supports both
weighted fusion and concatenation-based fusion.

The implementation is designed for multimodal perception, visuo-haptic
mapping, and feedback-oriented control pipelines.

## Usage

```python
from cross_attention import MultiHeadCrossAttention, Config

model = MultiHeadCrossAttention(Config())
output, weights = model(img_features, sig_features, text_features)
