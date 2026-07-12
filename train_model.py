import os
import sys

# Dynamically add the parent directory to sys.path to resolve absolute package imports
base_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(base_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

import time
import pickle
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from AI_Music_Generator.config import MODELS_DIR, SEQUENCE_LENGTH

from AI_Music_Generator.lstm_model import MusicLSTM
from AI_Music_Generator.transformer_model import MusicTransformer
from AI_Music_Generator.preprocess_dataset import get_preprocessed_data
from AI_Music_Generator.database import TrainingHistory, SessionLocal
from AI_Music_Generator.logger import logger

class MusicDataset(Dataset):
    """
    Custom Dataset to load sequences of note IDs.
    """
    def __init__(self, elements: list[str], vocab: dict, seq_len: int = SEQUENCE_LENGTH):
        self.seq_len = seq_len
        self.vocab = vocab
        self.data = [vocab[char] for char in elements]
        
    def __len__(self):
        return len(self.data) - self.seq_len

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.seq_len]
        y = self.data[idx + 1 : idx + self.seq_len + 1] # Sequence-to-Sequence training
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

def build_vocabulary(elements: list[str]) -> tuple[dict, list[str]]:
    """
    Builds vocabulary from extracted musical notes.
    """
    unique_elements = sorted(list(set(elements)))
    # Add special tokens
    if "rest" not in unique_elements:
        unique_elements.append("rest")
        
    vocab = {char: idx for idx, char in enumerate(unique_elements)}
    inv_vocab = unique_elements
    return vocab, inv_vocab

def get_training_data() -> tuple[DataLoader, dict, list[str]]:
    """
    Prepares dataset and returns DataLoader.
    """
    data = get_preprocessed_data()
    elements = data["elements"]
    
    if not elements:
        # Fallback if dataset is empty
        elements = ["C4", "E4", "G4", "C4", "E4", "G4", "rest"] * 100
        
    vocab, inv_vocab = build_vocabulary(elements)
    
    # Save vocab to models folder for generation later
    vocab_path = os.path.join(MODELS_DIR, "vocab.pkl")
    try:
        with open(vocab_path, "wb") as f:
            pickle.dump({"vocab": vocab, "inv_vocab": inv_vocab}, f)
    except Exception as e:
        logger.error(f"Error saving vocabulary cache: {e}")
        
    dataset = MusicDataset(elements, vocab)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True)
    return dataloader, vocab, inv_vocab

def train_network(
    model_type: str = "LSTM",
    epochs: int = 5,
    lr: float = 0.001,
    resume: bool = False,
    progress_callback = None
) -> str:
    """
    Trains the selected neural network (LSTM or Transformer).
    
    Args:
        model_type: Network to train ('LSTM' or 'Transformer').
        epochs: Number of training epochs.
        lr: Initial learning rate.
        resume: Whether to load checkpoint and resume training.
        progress_callback: A function taking (epoch, loss, accuracy, elapsed_time) for progress updates.
        
    Returns:
        Path to the saved model file.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training {model_type} model on device: {device}")
    
    dataloader, vocab, inv_vocab = get_training_data()
    vocab_size = len(vocab)
    
    # Instantiate appropriate model
    if model_type.upper() == "LSTM":
        model = MusicLSTM(vocab_size=vocab_size)
        checkpoint_path = os.path.join(MODELS_DIR, "lstm_checkpoint.pt")
        model_path = os.path.join(MODELS_DIR, "lstm_model.pth")
    else:
        model = MusicTransformer(vocab_size=vocab_size)
        checkpoint_path = os.path.join(MODELS_DIR, "transformer_checkpoint.pt")
        model_path = os.path.join(MODELS_DIR, "transformer_model.pth")
        
    model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)
    
    start_epoch = 1
    best_loss = float('inf')
    early_stop_patience = 3
    epochs_no_improve = 0
    
    # Resume from checkpoint if requested
    if resume and os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint['epoch'] + 1
            best_loss = checkpoint.get('loss', float('inf'))
            logger.info(f"Resumed training {model_type} from epoch {start_epoch-1} with Loss: {best_loss:.4f}")
        except Exception as e:
            logger.error(f"Failed to resume checkpoint: {e}. Starting fresh...")
            
    # Training Loop
    db = SessionLocal()
    for epoch in range(start_epoch, start_epoch + epochs):
        model.train()
        total_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        epoch_start_time = time.time()
        
        for batch_idx, (x, y) in enumerate(dataloader):
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            
            if model_type.upper() == "LSTM":
                # For LSTM, initialize hidden states
                h, c = model.init_hidden(x.size(0), device)
                logits, _ = model(x, (h, c))
            else:
                logits = model(x)
                
            # Logits shape: [batch_size, seq_len, vocab_size] -> transpose for CrossEntropyLoss
            loss = criterion(logits.view(-1, vocab_size), y.view(-1))
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            # Accuracy computation
            _, predicted = torch.max(logits, dim=-1)
            correct_predictions += (predicted == y).sum().item()
            total_predictions += y.numel()
            
        epoch_loss = total_loss / len(dataloader)
        epoch_acc = correct_predictions / total_predictions
        epoch_duration = time.time() - epoch_start_time
        
        # Step LR Scheduler
        scheduler.step()
        
        logger.info(f"Epoch {epoch} | Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f} | Time: {epoch_duration:.2f}s")
        
        # Save training history metric to DB
        try:
            history_record = TrainingHistory(
                model_type=model_type,
                epoch=epoch,
                loss=epoch_loss,
                accuracy=epoch_acc,
                duration_seconds=epoch_duration
            )
            db.add(history_record)
            db.commit()
        except Exception as e:
            db.rollback()
            logger.error(f"Error saving training history record to db: {e}")
            
        # Trigger progress callback if present
        if progress_callback:
            progress_callback(epoch, epoch_loss, epoch_acc, epoch_duration)
            
        # Save Checkpoint
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': epoch_loss,
        }, checkpoint_path)
        
        # Check early stopping & save best model weights
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            epochs_no_improve = 0
            # Save final model
            torch.save(model.state_dict(), model_path)
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                logger.info(f"Early stopping triggered after {epoch} epochs.")
                break
                
    db.close()
    
    # If final model doesn't exist, save current model weights
    if not os.path.exists(model_path):
        torch.save(model.state_dict(), model_path)
        
    logger.info(f"Saved completed {model_type} model weights to {model_path}")
    return model_path
