import math
import torch
from torch import nn
import torch.nn.functional as F

# 输入层embedding
src_ids = torch.tensor([
    [3, 4, 5],
    [3, 4, 6]
], dtype=torch.long)

embedding = nn.Embedding(10000, 8)
X_embed = embedding(src_ids)
print(src_ids.shape)            # (2, 3)
print(embedding.weight.shape)   # (10000, 8)
print(X_embed.shape)            # (2, 3, 8)

# 位置编码
def position_encoding(length, d, device=None):
    # 示例采用偶数维度，与本章 d=8 一致
    assert d % 2 == 0
    pos = torch.arange(length, device=device).float()[:, None]
    freq = 10000.0 ** (-torch.arange(0, d, 2, device=device).float() / d)
    angles = pos * freq                       # (length, d//2)
    pe = torch.zeros(length, d, device=device)
    pe[:, 0::2] = torch.sin(angles)
    pe[:, 1::2] = torch.cos(angles)
    return pe.unsqueeze(0)                    # (1, length, d)

pe = position_encoding(3, 8, X_embed.device)
X = math.sqrt(8) * X_embed + pe               # (2, 3, 8)，省略 Dropout

# 自注意力
W_q = nn.Linear(8, 8, bias=False)
W_k = nn.Linear(8, 8, bias=False)
W_v = nn.Linear(8, 8, bias=False)

Q = W_q(X)   # (2, 3, 8)
K = W_k(X)   # (2, 3, 8)
V = W_v(X)   # (2, 3, 8)

def scaled_attention(Q, K, V, blocked=None):
    scores = Q @ K.transpose(-2, -1)
    scores = scores / math.sqrt(K.shape[-1])
    if blocked is not None:
        # True 表示屏蔽。每一行至少留一个有效位置
        scores = scores.masked_fill(blocked, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ V, weights

a = torch.arange(9).reshape((3,3))
b = torch.arange(3)
print(a)
print(a+b)