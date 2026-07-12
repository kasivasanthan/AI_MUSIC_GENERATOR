import torch
import torch.nn as nn

class MusicLSTM(nn.Module):
    """
    An LSTM-based model for sequence prediction of notes/chords in music generation.
    """
    def __init__(self, vocab_size: int, embedding_dim: int = 128, hidden_dim: int = 256, num_layers: int = 2, dropout: float = 0.3):
        super(MusicLSTM, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Word embedding for notes/chords vocab
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # LSTM Layers
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True
        )
        
        # Dropout layer
        self.dropout = nn.Dropout(dropout)
        
        # Linear layer mapping hidden state to vocabulary logits
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x: torch.Tensor, hidden: tuple[torch.Tensor, torch.Tensor] = None) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Input sequence of token IDs of shape (batch_size, seq_len).
            hidden: Optional initial hidden states (h, c).
            
        Returns:
            A tuple of (logits, (h, c)) where logits is of shape (batch_size, seq_len, vocab_size).
        """
        # x shape: [batch, seq_len]
        embeds = self.embedding(x)
        # embeds shape: [batch, seq_len, embedding_dim]
        
        lstm_out, hidden = self.lstm(embeds, hidden)
        # lstm_out shape: [batch, seq_len, hidden_dim]
        
        out = self.dropout(lstm_out)
        logits = self.fc(out)
        # logits shape: [batch, seq_len, vocab_size]
        
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Initializes hidden states with zeros."""
        h = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        c = torch.zeros(self.num_layers, batch_size, self.hidden_dim).to(device)
        return (h, c)
