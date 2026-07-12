import os
import sys
import torch

# Dynamically add the parent directory to sys.path to resolve absolute package imports
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(os.path.dirname(base_dir))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from AI_Music_Generator.lstm_model import MusicLSTM
from AI_Music_Generator.transformer_model import MusicTransformer


def test_lstm_forward():
    """Verify LSTM initialization and forward pass logits shapes."""
    vocab_size = 50
    batch_size = 4
    seq_len = 16
    
    model = MusicLSTM(vocab_size=vocab_size, embedding_dim=32, hidden_dim=64, num_layers=1)
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    h, c = model.init_hidden(batch_size, device=torch.device("cpu"))
    logits, (h_n, c_n) = model(x, (h, c))
    
    # Check output shape: (batch_size, seq_len, vocab_size)
    assert logits.shape == (batch_size, seq_len, vocab_size)
    assert h_n.shape == (1, batch_size, 64)
    assert c_n.shape == (1, batch_size, 64)

def test_transformer_forward():
    """Verify Transformer positional embeddings and causal masked forward pass."""
    vocab_size = 50
    batch_size = 4
    seq_len = 16
    
    model = MusicTransformer(vocab_size=vocab_size, d_model=32, nhead=2, num_layers=1, dim_feedforward=64)
    x = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    logits = model(x)
    
    # Check output shape: (batch_size, seq_len, vocab_size)
    assert logits.shape == (batch_size, seq_len, vocab_size)
