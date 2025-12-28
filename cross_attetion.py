import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadCrossAttention(nn.Module):
    def __init__(self, config, is_causal=False):
        super().__init__()
        self.config = config
        self.is_causal = is_causal
        # Whether to use concatenation-based fusion strategy
        self.use_concat = getattr(config, 'use_concat', False)

        assert config.n_embd % config.n_heads == 0

        # Create Q, K, V projections for each cross-attention pair
        # img -> sig: image as Query, signal as Key and Value
        self.img_sig_q = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.img_sig_k = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.img_sig_v = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # sig -> text: signal as Query, text as Key and Value
        self.sig_text_q = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.sig_text_k = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.sig_text_v = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # text -> img: text as Query, image as Key and Value
        self.text_img_q = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.text_img_k = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.text_img_v = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # Output projection
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # If using concatenation-based fusion, add dimensionality reduction layer
        if self.use_concat:
            # Concatenation increases channel dimension by 3x, projection restores it
            self.concat_proj = nn.Linear(config.n_embd * 3, config.n_embd, bias=config.bias)
            self.concat_dropout = nn.Dropout(config.dropout)
            print("Using concatenation-based fusion with projection")
        else:
            # Learnable fusion weights (normalized via softmax)
            self.w1 = nn.Parameter(torch.tensor(1.0 / 3))  # img -> sig weight
            self.w2 = nn.Parameter(torch.tensor(1.0 / 3))  # sig -> text weight
            self.w3 = nn.Parameter(torch.tensor(1.0 / 3))  # text -> img weight
            print("Using weighted fusion strategy")

        # Dropout layers
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        self.n_heads = config.n_heads
        self.n_embd = config.n_embd

        # Flash Attention support (PyTorch >= 2.0)
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        if not self.flash:
            print("WARNING: using slow attention. Flash Attention requires PyTorch >= 2.0")
            self.register_buffer(
                "bias",
                torch.tril(torch.ones(config.block_size, config.block_size))
                .view(1, 1, config.block_size, config.block_size)
            )

    def _cross_attention(self, q_proj, k_proj, v_proj, query, key, value):
        """Generic cross-attention computation"""
        B, T, C = query.size()

        # Project Q, K, V
        q = q_proj(query)
        k = k_proj(key)
        v = v_proj(value)

        # Reshape for multi-head attention
        q = q.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        k = k.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)
        v = v.view(B, T, self.n_heads, C // self.n_heads).transpose(1, 2)

        # Attention computation
        if self.flash:
            y = torch.nn.functional.scaled_dot_product_attention(
                q, k, v,
                attn_mask=None,
                dropout_p=self.config.dropout if self.training else 0,
                is_causal=self.is_causal
            )
        else:
            att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
            if self.is_causal:
                att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v

        # Recombine attention heads
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return y

    def _concat_fusion(self, img_to_sig, sig_to_text, text_to_img):
        """Concatenation-based fusion strategy"""
        # Concatenate along channel dimension: [B, T, 3C]
        concatenated = torch.cat([img_to_sig, sig_to_text, text_to_img], dim=-1)

        # Project back to original dimension: [B, T, C]
        fused_output = self.concat_dropout(self.concat_proj(concatenated))

        # Return fixed average weights for interface consistency
        return fused_output, (0.333, 0.333, 0.333)

    def _weighted_fusion(self, img_to_sig, sig_to_text, text_to_img):
        """Learnable weighted fusion strategy"""
        # Normalize weights to sum to 1
        weights = F.softmax(torch.stack([self.w1, self.w2, self.w3]), dim=0)
        w1, w2, w3 = weights[0], weights[1], weights[2]

        # Weighted sum
        fused_output = w1 * img_to_sig + w2 * sig_to_text + w3 * text_to_img

        return fused_output, (w1.item(), w2.item(), w3.item())

    def forward(self, img_features, sig_features, text_features):
        """
        Args:
            img_features: image features of shape (B, T, C)
            sig_features: signal features of shape (B, T, C)
            text_features: text features of shape (B, T, C)
        """
        # 1. Image -> Signal cross-attention
        img_to_sig = self._cross_attention(
            self.img_sig_q, self.img_sig_k, self.img_sig_v,
            img_features, sig_features, sig_features
        )

        # 2. Signal -> Text cross-attention
        sig_to_text = self._cross_attention(
            self.sig_text_q, self.sig_text_k, self.sig_text_v,
            sig_features, text_features, text_features
        )

        # 3. Text -> Image cross-attention
        text_to_img = self._cross_attention(
            self.text_img_q, self.text_img_k, self.text_img_v,
            text_features, img_features, img_features
        )

        # Fusion
        if self.use_concat:
            fused_output, weights = self._concat_fusion(img_to_sig, sig_to_text, text_to_img)
        else:
            fused_output, weights = self._weighted_fusion(img_to_sig, sig_to_text, text_to_img)

        # Output projection with residual dropout
        output = self.resid_dropout(self.c_proj(fused_output))

        return output, weights


class Config:
    def __init__(self, use_concat=False):
        self.n_embd = 512
        self.n_heads = 8
        self.dropout = 0.2
        self.block_size = 1024
        self.bias = False
        # Whether to use concatenation-based fusion
        self.use_concat = use_concat


# Test code
if __name__ == "__main__":
    # Test both fusion strategies
    B, T, C = 2, 128, 512  # batch size, sequence length, embedding dimension

    img_features = torch.randn(B, T, C)
    sig_features = torch.randn(B, T, C)
    text_features = torch.randn(B, T, C)

    print("=== Testing weighted fusion strategy ===")
    config1 = Config(use_concat=False)
    cross_attn1 = MultiHeadCrossAttention(config1, is_causal=False)
    output1, weights1 = cross_attn1(img_features, sig_features, text_features)
    print(f"Output shape: {output1.shape}")
    print(f"Fusion weights: img->sig: {weights1[0]:.3f}, sig->text: {weights1[1]:.3f}, text->img: {weights1[2]:.3f}")

    print("\n=== Testing concatenation-based fusion strategy ===")
    config2 = Config(use_concat=True)
    cross_attn2 = MultiHeadCrossAttention(config2, is_causal=False)
    output2, weights2 = cross_attn2(img_features, sig_features, text_features)
    print(f"Output shape: {output2.shape}")
    print(f"Weights (fixed for concatenation): {weights2}")

    # Verify output shapes are identical
    assert output1.shape == output2.shape, "Outputs from both fusion strategies should have the same shape"
    print(f"\n✓ Output shapes match: {output1.shape}")
