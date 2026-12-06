# transformer_blocks.py

# import all the necessary modules
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------
# Self-Attention Head

class SelfAttentionHead(nn.Module):
    def __init__(self, embedding_dim, block_size, head_size):
        super().__init__()
        self.key = nn.Linear(embedding_dim, head_size, bias=False)
        self.query = nn.Linear(embedding_dim, head_size, bias=False)
        self.value = nn.Linear(embedding_dim, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        wei = q @ k.transpose(-2, -1) / (C ** 0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = F.softmax(wei, dim=-1)
        v = self.value(x)
        out = wei @ v
        return out
    
# Self-Attention Head Learning Points:
# Attention mechanism is a key component of the transformer architecture that allows the model to focus on different parts of the input sequence when computing the output representation.
# class SelfAttentionHead is a PyTorch module that implements a single head of self-attention mechanism.
    # input sequence means a sequence of tokens that are fed into the model for processing.
        # a token is a single unit of text, such as a word or a subword, that is used as input to the model.
        # the processing refers to the computation of the output representation of the input sequence using self-attention mechanism.
    # input sequence is processed by computing key, query, and value matrices using linear layers.
        # key, query and value matrices is a representation of the input sequence that is used to compute attention weights.
        # attention weights is a set of weights that determine how much each token in the input sequence should contribute to the output representation.
        # weights are computed by taking the dot product of the query and key matrices, scaling them by the square root of the embedding dimension, and applying a softmax function to obtain a probability distribution over the input sequence.
    # linear layers mean that the model can learn a linear transformation of the input sequence to compute the key, query, and value matrices.
    # a single head means that the model can attend to one representation of the input sequence at a time.
    # self-attention is a mechanism that allows the model to weigh the importance of different parts of the input sequence when computing the output representation. 
    # a single head of self-attention allows the model to focus on different parts of the input sequence when computing the output representation. 
# It takes an input tensor x of shape (B, T, C) where B is the batch size, T is the sequence length, and C is the embedding dimension.
    # a tensor is a multi-dimensional array that can be used to represent data in PyTorch.
    # an batch size is the number of input sequences that are processed together in one forward pass of the model.
    # a sequence length is the number of tokens in the input sequence.
    # an embedding dimension is the size of the vector representation of each token in the input sequence.
        # vector representation is a way to represent words or tokens as numerical vectors in a high-dimensional space.
            # vector means a mathematical object that has both magnitude and direction, and can be represented as an array of numbers.
            # high dimensional space means a mathematical space with many dimensions, where each dimension corresponds to a feature of the data.
            # the vector representation captures the semantic meaning of the words or tokens and allows the model to learn relationships between them.
    # The class has three linear layers for computing the key, query, and value matrices.
        # a linear layer is a fully connected layer that applies a linear transformation to the input tensor.
        # a linear transformation is a mathematical operation that maps input data to output data using a matrix multiplication and an offset.
        # offset is a bias term that is added to the output of the linear transformation.
# It also has a lower triangular matrix tril that is used to mask out future positions in the attention weights. 
# The forward method computes the attention weights and applies them to the value matrix to produce the output tensor.    
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


# ----------------------------
# Multi-Head Attention

class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, block_size, num_heads):
        super().__init__()
        head_size = embedding_dim // num_heads
        self.heads = nn.ModuleList([SelfAttentionHead(embedding_dim, block_size, head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(num_heads * head_size, embedding_dim)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)
    
# Multi-Head Attention Learning Points:
# class MultiHeadAttention is a PyTorch module that implements multi-head self-attention mechanism.
    # multi-head self-attention means that the model can attend to multiple representations of the input sequence at the same time.
    # it allows the model to capture different aspects of the input sequence and learn more complex relationships between tokens.
    # the difference between single-head and multi-head self-attention is that single-head self-attention can only attend to one representation of the input sequence at a time, while multi-head self-attention can attend to multiple representations simultaneously.
    # the reason why we need both single-head and multi-head self-attention is that single-head self-attention can capture simple relationships between tokens, while multi-head self-attention can capture more complex relationships by attending to different parts of the input sequence simultaneously.
    # this helps the model to learn more robust and expressive representations of the input sequence.
# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


# ----------------------------
# Feed Forward Network

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd)
        )
    def forward(self, x):
        return self.net(x)
    # forward pass 
        # the forward method applies the feed-forward network to the input tensor x and returns the output tensor.
        # provide data to the model and get the output from the model.
        # model gets training data and learns from it to make predictions on new data while calculating the loss
    # backward pass
        # on the basis of the loss, the model updates its parameters using backpropagation to minimize the loss and improve its performance on the task.
        
    
# Feed Forward Network Learning Points:
# class FeedForward is a PyTorch module that implements a feed-forward neural network.
# a feed-forward neural network is a type of neural network where the information flows in one direction, from the input layer to the output layer, without any cycles or loops.
# it consists of two linear layers with a ReLU activation function in between.
# an activation function is a mathematical function that introduces non-linearity into the neural network, allowing it to learn complex relationships between the input and output.
    # non linearity means that the output of the neural network is not a linear function of the input, allowing it to capture more complex relationships between the input and output.
    # relationship means the connection or association between two or more variables, where a change in one variable can affect the other variable(s).
# ReLU (Rectified Linear Unit) is a non-linear activation function that replaces all negative values in the input with zero and keeps positive values unchanged.
# this means that the feed-forward network can learn non-linear transformations of the input data, which allows it to capture more complex relationships between the input and output.
# the first linear layer expands the embedding dimension by a factor of 4
# the second linear layer projects it back to the original embedding dimension.
# the purpose of the feed-forward network is to introduce non-linearity and increase the model's capacity to learn complex representations of the input sequence.
# the feed-forward network is applied independently to each position in the input sequence, allowing the model to learn position-wise transformations of the input representations.
# -----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------


# ----------------------------
# Transformer Block

class Block(nn.Module):
    def __init__(self, embedding_dim, block_size, n_heads):
        super().__init__()
        self.sa = MultiHeadAttention(embedding_dim, block_size, n_heads)
        self.ffwd = FeedForward(embedding_dim)
        self.ln1 = nn.LayerNorm(embedding_dim)
        self.ln2 = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
# -----------------------------------------------------------------------------------------
