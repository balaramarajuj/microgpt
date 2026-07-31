# tests/test_pepper.py
import torch
from Transformer import Pepper, GPTConfig

def test_model_forward():
    # 1. Initialize with lightweight config for ultra-fast testing
    config = GPTConfig(block_size=64, n_layer=2, n_head=4, n_embd=128)
    model = Pepper(config)
    
    # 2. Create fake tokens batch (B=4, T=16)
    fake_inputs = torch.randint(0, config.vocab_size, (4, 16))
    fake_targets = torch.randint(0, config.vocab_size, (4, 16))
    
    # 3. Run forward pass
    logits, loss = model(fake_inputs, fake_targets)
    
    expected_flat_tokens = 4 * 16 # B * T = 64
    
    assert logits is not None, "Logits should not be None"
    assert loss is not None, "Loss should be calculated when targets are provided"
    assert logits.shape == (expected_flat_tokens, config.vocab_size), f"Expected shape ({expected_flat_tokens}, {config.vocab_size}), got {logits.shape}"
    assert loss.item() > 0, "Loss value should be a positive number"
