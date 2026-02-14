import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import pickle
import sys
import io
import math
import random

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

# ========== Data Loading ==========
file_path = r"C:\Users\sondo\OneDrive - Alexandria National University\Desktop\pattern final\TinyStories_all_data\cleaned_stories.txt"
with open(file_path, "r", encoding="utf-8") as f:
    all_stories = f.readlines()

full_text = " ".join([story.strip() for story in all_stories])

# ========== Data Splitting ==========
fraction = 0.001
subset_len = int(len(full_text) * fraction)
train_text = full_text[:subset_len]
valid_text = full_text[subset_len:subset_len + 10000]
test_text = full_text[subset_len + 10000:subset_len + 20000]  # Additional test set

# ========== Vocabulary ==========
chars = sorted(list(set(train_text)))
vocab_size = len(chars)
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for ch, i in stoi.items()}

def encode(s): 
    return [stoi[c] for c in s if c in stoi]

def decode(l): 
    return ''.join([itos[i] for i in l])

# Encode all datasets
train_data = torch.tensor(encode(train_text), dtype=torch.long)
valid_data = torch.tensor(encode(valid_text), dtype=torch.long)
test_data = torch.tensor(encode(test_text), dtype=torch.long)

# Save vocabulary
with open("vocab.pkl", "wb") as f:
    pickle.dump((stoi, itos), f)

print(f"✅ Vocab size: {vocab_size}")
print(f"✅ Train length: {len(train_data)}, Valid length: {len(valid_data)}, Test length: {len(test_data)}")

# ========== Dataset ==========
class CharDataset(Dataset):
    def __init__(self, data, block_size):
        self.data = data  # The entire dataset (all encoded text)
        self.block_size = block_size  # Length of each sequence input to the model

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # Get a sequence of length block_size starting at idx as input x
        x = self.data[idx:idx+self.block_size]
        # The target y is the same sequence shifted by one character (predict next char)
        y = self.data[idx+1:idx+self.block_size+1]
        return x, y 


# ========== From-Scratch Attention Implementation ==========
class SelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        # Ensure embedding dimension is divisible by number of heads for splitting evenly
        assert embed_dim % num_heads == 0, "Embedding dimension must be divisible by number of heads"
        
        self.embed_dim = embed_dim  # Total embedding dimension
        self.num_heads = num_heads  # Number of attention heads
        self.head_dim = embed_dim // num_heads  # Dimension per attention head
        
        # Linear layer generate Query (Q), Key (K), and Value (V) vectors
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        # Linear layer to project the concatenated outputs from all heads back to embed_dim
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(0.1)
        
    def forward(self, x):
        B, T, C = x.shape  # Batch size, sequence length, embedding dimension
        
        # Output shape after qkv: (B, T, 3 * embed_dim)
        # Reshape to (B, T, 3, num_heads, head_dim) and permute to (3, B, num_heads, T, head_dim)
        qkv = self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        
        # Split Q, K, V for separate use
        q, k, v = qkv[0], qkv[1], qkv[2]  # Each shape: (B, num_heads, T, head_dim)
        
        # Calculate scaled dot-product attention scores
        # matmul of Q and K-transpose over last two dimensions
        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        
        # Apply softmax to normalize attention scores to probabilities
        attn = F.softmax(attn, dim=-1)
        
        # Apply dropout to attention weights to prevent overfitting
        attn = self.dropout(attn)
        
        # Multiply attention weights by the value vectors
        # Then transpose and reshape to combine all heads back into embedding dimension
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        
        # Final linear projection to get output of self-attention layer
        return self.proj(out)

# ========== GPT-2 Implementation ==========
class GPT2Block(nn.Module):
    def __init__(self, embed_dim, num_heads, ff_dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)  # Layer normalization before self-attention
        self.attn = SelfAttention(embed_dim, num_heads)  # Multi-head self-attention layer
        self.ln2 = nn.LayerNorm(embed_dim)  # Layer normalization before feed-forward
        self.ff = nn.Sequential(             # Feed-forward network with GELU activation and dropout
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(0.1)
        )
        
    def forward(self, x):
        x = x + self.attn(self.ln1(x))  # Residual connection around self-attention
        x = x + self.ff(self.ln2(x))    # Residual connection around feed-forward network
        return x

class GPT2(nn.Module):
    def __init__(self, vocab_size, embed_dim, num_heads, ff_dim, num_layers, block_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)  # Token embedding layer
        self.pos_emb = nn.Parameter(torch.zeros(1, block_size, embed_dim))  # Learned positional embeddings
        self.drop = nn.Dropout(0.1)  # Dropout layer
        self.blocks = nn.Sequential(*[
            GPT2Block(embed_dim, num_heads, ff_dim) for _ in range(num_layers) #allows the model to learn context and patterns
        ])  
        self.ln_f = nn.LayerNorm(embed_dim)  # normalization step to stabilize outputs before prediction.
        self.head = nn.Linear(embed_dim, vocab_size)  # Output linear layer projecting to vocabulary size
        
        self.apply(self._init_weights)  # Initialize weights
        
    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)  # Normal initialization
            if isinstance(module, nn.Linear) and module.bias is not None:
                torch.nn.init.zeros_(module.bias)  # Zero biases for linear layers
        elif isinstance(module, nn.LayerNorm): 
            torch.nn.init.zeros_(module.bias)    # Zero bias for LayerNorm
            torch.nn.init.ones_(module.weight)   # Ones weight for LayerNorm
            
    def forward(self, x):
        B, T = x.size()  # B = batch size, T = sequence length 
        tok_emb = self.token_emb(x)          # Get token embeddings for input
        pos_emb = self.pos_emb[:, :T, :]     # Slice positional embeddings according to input length
        x = self.drop(tok_emb + pos_emb)     # Add embeddings and apply dropout
        x = self.blocks(x)                    # Pass through transformer blocks
        x = self.ln_f(x)                     # Apply final layer norm
        return self.head(x)                   # Project to vocabulary logits

# ========== Training Setup ==========
block_size = 128         # Maximum context length for input sequences
batch_size = 64          # Number of samples per batch
embed_dim = 256          # Embedding dimension size
num_heads = 4            # Number of attention heads
ff_dim = 1024            # Dimension of feed-forward layer inside transformer block
num_layers = 4           # Number of transformer blocks
epochs = 5               # Number of training epochs
lr = 3e-4                # Learning rate for optimizer

device = 'cuda' if torch.cuda.is_available() else 'cpu'  # Use GPU if available

train_dataset = CharDataset(train_data, block_size)  # Dataset for training
valid_dataset = CharDataset(valid_data, block_size)  # Dataset for validation
test_dataset = CharDataset(test_data, block_size)    # Dataset for testing

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # DataLoader for training (shuffled)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size)                # DataLoader for validation
test_loader = DataLoader(test_dataset, batch_size=batch_size)                  # DataLoader for testing

model = GPT2(vocab_size, embed_dim, num_heads, ff_dim, num_layers, block_size).to(device) 
optimizer = torch.optim.AdamW(model.parameters(), lr=lr)  # AdamW optimizer for training
loss_fn = nn.CrossEntropyLoss()                           # Cross-entropy loss for language modeling

# ========== Perplexity Calculation ==========
def calculate_perplexity(model, loader):
    model.eval()          # Set model to evaluation mode (disable dropout, etc.)
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():  # Disable gradient computation for efficiency
        for xb, yb in tqdm(loader, desc="Calculating perplexity"):  # Iterate over batches
            xb, yb = xb.to(device), yb.to(device)  # Move data to device
            logits = model(xb)                     # Forward pass to get predictions
            loss = loss_fn(logits.view(-1, vocab_size), yb.view(-1))  # Compute loss flattening batch and seq dims
            total_loss += loss.item() * yb.numel()  # Accumulate weighted loss by number of tokens
            total_tokens += yb.numel()               # Count total number of tokens
    
    avg_loss = total_loss / total_tokens     # Average loss per token
    perplexity = math.exp(avg_loss)          # Calculate perplexity by exponentiating average loss
    return perplexity


# ========== Advanced Text Generation (Modified) ==========
@torch.no_grad()
def generate_text(model, start_text, max_len=200, temperature=1.0, top_k=None, top_p=None):
    model.eval()
    input_ids = torch.tensor(encode(start_text), dtype=torch.long).unsqueeze(0).to(device)
    
    for _ in range(max_len):
        if input_ids.size(1) > block_size:
            input_ids = input_ids[:, -block_size:]
            
        logits = model(input_ids)
        logits = logits[:, -1, :] / temperature
        
        # Apply top-k filtering (ensure k is not larger than vocab size)
        if top_k is not None:
            k = min(top_k, logits.size(-1))  # Ensure k doesn't exceed vocab size
            v, _ = torch.topk(logits, k)
            logits[logits < v[:, [-1]]] = -float('Inf')
            
        # Apply top-p (nucleus) sampling
        if top_p is not None:
            sorted_logits, sorted_indices = torch.sort(logits, descending=True)
            cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > top_p
            # Shift the indices to the right to keep first token above threshold
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = 0
            
            indices_to_remove = sorted_indices[sorted_indices_to_remove]
            logits[..., indices_to_remove] = -float('Inf')
        
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        input_ids = torch.cat([input_ids, next_token], dim=1)
    
    return decode(input_ids[0].tolist())


# ========== Training Loop ==========
for epoch in range(epochs):
    model.train()  # Set model to training mode (enable dropout, gradients, etc.)
    pbar = tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]")  # Progress bar for training
    total_train_loss = 0
    
    for xb, yb in pbar:
        xb, yb = xb.to(device), yb.to(device)  # Move batch to GPU/CPU
        
        logits = model(xb)  # Forward pass: get predictions
        loss = loss_fn(logits.view(-1, vocab_size), yb.view(-1))  # Compute cross-entropy loss
        
        optimizer.zero_grad()  # Zero gradients from previous step
        loss.backward()        # Backpropagate loss to compute gradients
        optimizer.step()       # Update model weights
        
        total_train_loss += loss.item()  # Accumulate training loss
        
        pbar.set_postfix(train_loss=loss.item())  # Update progress bar with current loss
    
    avg_train_loss = total_train_loss / len(train_loader)  # Average training loss per batch
    
    # ========== Validation ==========
    model.eval()  # Set model to evaluation mode (disable dropout, no grad)
    total_val_loss = 0
    with torch.no_grad():  # No gradient computations during validation
        for xb, yb in valid_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)  # Forward pass
            val_loss = loss_fn(logits.view(-1, vocab_size), yb.view(-1))  # Compute validation loss
            total_val_loss += val_loss.item()  # Accumulate validation loss

    avg_val_loss = total_val_loss / len(valid_loader)  # Average validation loss
    
    print(f"✅ Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    avg_val_loss = total_val_loss / len(valid_loader)
    print(f"✅ Epoch {epoch+1} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

# ========== Final Evaluation ==========
print("\n⭐ Final Evaluation ⭐")

# Calculate perplexity on test set
test_perplexity = calculate_perplexity(model, test_loader)
print(f"✅ Test Perplexity: {test_perplexity:.2f}")

# Generate samples with different decoding methods
prompts = [
    "Once upon a time",
    "The king said",
    "In a faraway land",
    "The little girl",
    "The scientist discovered"
]

print("\n📝 Generated Text Samples:")
for prompt in prompts:
    generated = generate_text(model, prompt, max_len=200, temperature=1.0, top_k=50, top_p=0.9)
    print(f"\nPrompt: {prompt}\nGenerated:\n{generated}\n{'-'*50}")

