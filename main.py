import torch
from attention import scaled_dot_product_attention
from visualize import plot_attention
sentence = "the cat sat on the mat"
tokens = sentence.split()
torch.manual_seed(0)
embeddings = torch.randn(len(tokens), 8)
W_Q = torch.randn(8, 8)
W_K = torch.randn(8, 8)
W_V = torch.randn(8, 8)
Q = embeddings @ W_Q
K = embeddings @ W_K
V = embeddings @ W_V
output, attention_weights = scaled_dot_product_attention(Q, K, V)
plot_attention(attention_weights.detach().numpy(), tokens)
