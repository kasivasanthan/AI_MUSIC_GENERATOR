import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """
    Implements standard sinusoidal positional encoding to inject sequence order info.
    """
    def __init__(self, d_model: int, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape [1, max_len, d_model]
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Adds positional encoding to the input embedding.
        x shape: [batch_size, seq_len, d_model]
        """
        return x + self.pe[:, :x.size(1)]

class MusicTransformer(nn.Module):
    """
    A Decoder-only Transformer model using causal masking for notes/chords generation.
    """
    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4, num_layers: int = 2, dim_feedforward: int = 256, dropout: float = 0.1):
        super(MusicTransformer, self).__init__()
        self.d_model = d_model
        
        # Word embedding
        self.embedding = nn.Embedding(vocab_size, d_model)
        # Positional encoding
        self.pos_encoder = PositionalEncoding(d_model)
        
        # Transformer Decoder Layer (Using Encoder layers with causal mask behaves like a decoder)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Fully connected projection to vocabulary size
        self.fc = nn.Linear(d_model, vocab_size)

    def _generate_square_subsequent_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        """Generates a causal upper triangular mask for self-attention."""
        mask = (torch.triu(torch.ones(sz, sz, device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input sequence of token IDs of shape (batch_size, seq_len).
            
        Returns:
            Logits of shape (batch_size, seq_len, vocab_size).
        """
        # x shape: [batch, seq_len]
        seq_len = x.size(1)
        
        # Embed and add positional encoding
        out = self.embedding(x) * math.sqrt(self.d_model)
        out = self.pos_encoder(out)
        
        # Create causal mask to block future tokens
        mask = self._generate_square_subsequent_mask(seq_len, x.device)
        
        # Pass through transformer block
        out = self.transformer(out, mask=mask, is_causal=True)
        
        # Output project logits
        logits = self.fc(out)
        return logits
