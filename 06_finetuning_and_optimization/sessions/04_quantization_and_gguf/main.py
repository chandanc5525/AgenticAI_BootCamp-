"""Session 04 - Quantization (and what GGUF is).

Goal: store float32 weights as int8 (or int4) to make models 4-8x smaller.
    scale = max(|w|) / 127
    q     = round(w / scale)      -> int8
    w_hat = q * scale             -> back to float (with small error)
GGUF is the file format Ollama / llama.cpp use for quantized models.
Run: python main.py
"""

import torch


def quantize(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, float]:
    max_int = 2 ** (bits - 1) - 1                     # 127 for 8-bit, 7 for 4-bit
    scale = w.abs().max().item() / max_int
    q = torch.clamp(torch.round(w / scale), -max_int, max_int).to(torch.int8)
    return q, scale


def dequantize(q: torch.Tensor, scale: float) -> torch.Tensor:
    return q.float() * scale


def main() -> None:
    torch.manual_seed(0)
    w = torch.randn(1024, 1024) * 0.02                # a typical weight matrix

    print(f"float32 size: {w.numel() * 4 / 1e6:.2f} MB")
    for bits in (8, 4):
        q, scale = quantize(w, bits)
        w_hat = dequantize(q, scale)
        error = (w - w_hat).abs().mean().item()
        size_mb = w.numel() * bits / 8 / 1e6
        print(f"int{bits} size:    {size_mb:.2f} MB | mean abs error: {error:.6f}")

    print("\nEffect on a layer's output:")
    x = torch.randn(4, 1024)
    q8, s8 = quantize(w, 8)
    diff = (x @ w - x @ dequantize(q8, s8)).abs().mean().item()
    print(f"int8 output difference: {diff:.5f} (tiny compared to values around 0.6)")

    print("\nUsing a GGUF model with Ollama (run in terminal):")
    print("  ollama pull qwen3:1.7b        # Ollama's default tags are already 4-bit (Q4_K_M)")
    print("  ollama show qwen3:1.7b        # look for 'quantization' in the output")
    print("  ollama run  qwen3:1.7b")


if __name__ == "__main__":
    main()
