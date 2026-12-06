# import torch and random modules 
import code
from pydoc import text

import torch
import torch.nn as nn
import torch.nn.functional as F
import random

from transformer_block import Block
# line 7 imports Block class from transformer_blocks.py file
# this is necessary because the Block class is used to create the transformer blocks in the GPT model
# LLM (Large Language Model) is a type of neural network that is trained on large amounts of text data to generate human-like text
# LLM architecture is based on the transformer architecture, which uses self-attention mechanisms to process input sequences and generate output sequences
# GPT model is a type of transformer model that uses self-attention mechanisms to generate text based on input prompts

# check versions
import platform
# print(f"PyTorch version: {torch.__version__}")
# print("CPU:", platform.processor() if torch.cpu.is_available() else 'N/A')

# data set for testing the model
dataset = [
    "The quick brown fox jumps over the lazy dog. ",
    "Pack my box with five dozen liquor jugs. ",
    "Sphinx of black quartz, judge my vow. ",
    "A journey of a thousand miles begins with a single step. ",
    "To be or not to be, that is the question. ",
    "All that glitters is not gold. ",
    "The pen is mightier than the sword. ",
    "A picture is worth a thousand words. ",
    "Actions speak louder than words. ",
    "Beauty is in the eye of the beholder. ",
    "The early bird catches the worm. ",
    "A watched pot never boils. ",
    "When in Rome, do as the Romans do. ",
    "The grass is always greener on the other side. ",
    "Hi my name is Arman"
]

# pre proccessing steps
    # neccessary to convert the text data into a format that can be used by the model
    # 1. Tokenization: Convert text into tokens (words or subwords)
    # 2. Encoding: Convert tokens into numerical representations (IDs)
    # 3. Padding: Ensure all sequences have the same length
    # 4. Attention Masking: Create a mask to ignore padding tokens during attention computation
    
# 1. Add <END> token to each sentence in the dataset which is used to teach the model the boundary of the sentence and when to stop generating text
dataset_end = [sentence + "<END>" for sentence in dataset]
text = " ".join(dataset_end)
# print("Processed text:", text)


# 2. Create Tokenizer
    # Tokenizer is a tool that converts text into tokens (words or subwords) and assigns a unique ID to each token
    # it is used to convert the input text into a format that can be processed by the model
    # it is also used to convert the output of the model back into text
    # in real life scenarios, we use pre-trained tokenizers like BERT tokenizer or GPT tokenizer which are trained on large datasets and can handle a wide range of text inputs
        # BPE (Byte Pair Encoding) is a popular subword tokenization algorithm that splits words into subword units based on their frequency in the training data
        # SentencePiece is another popular subword tokenization algorithm that uses a unigram language model to generate subword units
        # BERT tokenizer is a pre-trained tokenizer that uses WordPiece tokenization and is trained on a large corpus of text data
words = list(set(text.split())) # splitting the text on the basis of white spaces 
# print("Unique words:", words)
vocab_size = len(words)
#print("Vocabulary size:", vocab_size)
# vocab_size is the number of unique words in the dataset which is the collection of unique words that the model will use to predict the next word
# currently the words are strings, but we need to convert them into numerical representations (IDs) for the model to process them
wordtoidx = {word: idx for idx, word in enumerate(words)} # mapping each word to a unique index
# print("Word to index mapping:", wordtoidx)
idxtoword = {idx: word for word, idx in wordtoidx.items()} # mapping each index to a unique word
# print("Index to word mapping:", idxtoword)


# 3. Data tensor conversion
    # we need to convert the text data into a tensor format that can be used by the model since we can not feed the text data directly into the model
    # a tensor is a multi-dimensional array that can be used to represent data in a format that can be processed by the model
    # converting the text data into a tensor format that can be used by the model
data = torch.tensor([wordtoidx[word] for word in text.split()], dtype=torch.long)
# print("Data tensor:", data)
# print("Length of data tensor:", len(data))


# 4. Hyperparameter defination
    # When working on large scale problems or datasets, we never give the entire dataset to the model at once, instead we divide the dataset into smaller chunks called batches and feed them to the model one at a time
    # we need to write a function that will take the data tensor and divide it into batches of a specified size
    # We define the batch size to control how many samples we want to feed to the model at once
    # Batch size is the number of samples that will be passed through the model at once during training
    # Before make the batch function, we need to define some hyperparameters that will be used in the model training process
    # Hyperparameters are the parameters that are set before training the model and are not learned during training
    # they control the learning process and affect the performance of the model
block_size = 6
embedding_dim = 32
n_heads = 2
n_layers = 2
learning_rate = 1e-3
epochs = 1000

#definition of hyperparameters:
    # block_size: the maximum length of the input sequence that the model can process at once
        # it is also known as the context window size, which determines how many tokens the model can attend to at once
        # the '6' means the LLM will look at the previous 6 words and on the basis of those words, predict the next word
    # embedding_dim: the size of the embedding vector that represents each token in the input sequence
        # for each word there will be a vector (list of 32 floating point values to represent the word in a high dimensional space) that will represent the word in the model
    # n_heads: the number of attention heads in the multi-head self-attention mechanism
    # n_layers: the number of transformer blocks in the model
    # learning_rate: the step size used by the optimizer to update the model parameters during training
    # epochs: the number of times the model will iterate over the entire training dataset during training


# 5. Batch processing function
def get_batch(batch_size=16):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x, y
# ix is a tensor of random indices that are used to select a batch of data from the data tensor
# x is a tensor of input sequences that are used to predict the next token in the sequence
# y is a tensor of target sequences that are used to compute the loss during training


# 6. Model definition
    # we will define a class called GPT that will inherit from nn.Module which is the base
class TinyGPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, embedding_dim)
        
        self.position_embedding_table = nn.Embedding(block_size, embedding_dim)
        self.blocks = nn.Sequential(*[Block(embedding_dim, block_size, n_heads) for _ in range(n_layers)])
        
        self.ln_f = nn.LayerNorm(embedding_dim)
        self.head = nn.Linear(embedding_dim, vocab_size)

# explanation of the model definition:
    # The TinyGPT class defines the architecture of the GPT model.
    # The model consists of an embedding layer for tokens, an embedding layer for positions, a sequence of transformer blocks, a layer normalization layer, and a linear output layer.
    # The token embedding layer converts token IDs into dense vectors of size embedding_dim.
    # The position embedding layer adds positional information to the token embeddings, allowing the model to understand the order of tokens in the input sequence.
    # The transformer blocks apply self-attention and feed-forward networks to process the input sequence and learn complex representations.
    # The layer normalization layer normalizes the output of the transformer blocks to improve training stability.
    # The linear output layer projects the final representations to the vocabulary size, allowing the model to predict the next token in the sequence.
    
    
    # 7. Forward pass
        # The forward method defines how the input data flows through the model during the forward pass.
    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            B, T, C = logits.shape
            loss = F.cross_entropy(logits.view(B*T, C), targets.view(B*T))
        return logits, loss
    # code explanation:
        # The forward method takes input indices (idx) and optional target indices (targets) as input.
        # It computes the token embeddings and position embeddings, adds them together, and passes the result through the transformer blocks.
        # The output of the transformer blocks is normalized and projected to the vocabulary size using the linear output layer.
        # If target indices are provided, the method computes the cross-entropy loss between the predicted logits and the target indices.
        # cross-entropy loss is a common loss function used for classification tasks, measuring the difference between the predicted probability distribution and the true distribution of the target classes.
        # loss is used to evaluate the performance of the model during training and guide the optimization process to improve the model's predictions.
    
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx
    # code explanation:
        # The generate method generates new tokens based on the input indices (idx) and the specified number of new tokens (max_new_tokens).
        # It iteratively predicts the next token by conditioning on the last block_size tokens of the input sequence.   
        # The method computes the logits for the next token, applies softmax to obtain probabilities, and samples the next token from the probability distribution.


# Model training and evaluation        
model = TinyGPT()
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

for step in range(epochs):
    xb, yb = get_batch()
    logits, loss = model(xb, yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if step % 100 == 0:
        print(f"Step {step}, Loss: {loss.item():.4f}")
# code explanation:
    # The model is instantiated, and the AdamW optimizer is created to update the model parameters
    # The training loop iterates for the specified number of epochs, fetching batches of data, computing the loss, performing backpropagation, and updating the model parameters.
    # The loss is printed every 100 steps to monitor the training progress.
    # After training, the model can be used to generate new text based on input prompts by calling the generate method.


# Model testing and text generation
context = torch.tensor([[wordtoidx["Hi"]]], dtype=torch.long)
out = model.generate(context, max_new_tokens=20)

print(" ".join(idxtoword[int(i)] for i in out[0]))
# code explanation:
    # The model is tested by providing a context tensor containing the token ID for the word "Hi" and generating 20 new tokens based on that context.
    # The generated token IDs are converted back to words using the idxtoword mapping and printed as a space-separated string to display the generated text. 
     

