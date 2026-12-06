# Design decisions

This file records why the Mini GPT is built the way it is, and what each choice costs. The project's goal is **learning how a transformer works**, so most decisions favor "easy to read and inspect" over "best performance".

## 1. Word-level tokenizer built by hand

**Decision:** Split the text on whitespace, give every unique word an integer ID, and keep two dictionaries (`wordtoidx`, `idxtoword`).

**Why:** With 81 words, the whole vocabulary can be printed and understood. Real tokenizers (BPE, SentencePiece) hide this step behind a library.

**Trade-offs:**
- Punctuation stays attached (`dog.` and `dog` are different tokens).
- Any word outside the training text cannot be encoded (`KeyError`).
- The vocabulary grows with every new word, which does not scale.

**Would change with more time:** character-level tokens (no unknown words) or BPE (efficient subwords).

## 2. An `<END>` marker after every sentence

**Decision:** Append `<END>` to each sentence before joining them into one long text.

**Why:** The model sees one continuous stream of words. Without a marker it has no way to learn where one sentence stops and the next begins.

**Trade-offs:**
- The last sentence has no trailing space, so it becomes the token `Arman<END>` instead of `Arman` followed by `<END>`. This is a small bug-like quirk of the string handling, and it shows up in generated text.
- Generation does not yet stop when it produces `<END>`; it always emits a fixed number of words.

## 3. One small, fixed training text

**Decision:** Use 15 short sentences, including well-known proverbs and pangrams, plus one personal sentence ("Hi my name is Arman").

**Why:** It trains in seconds on a CPU, so the full loop can be run and rerun while learning. The personal sentence gives an easy way to check whether the model has learned anything: prompting with `Hi` should lead towards it.

**Trade-offs:** 125 tokens is far too little for the model to generalize. It memorizes. A low loss does not mean good language ability.

## 4. Small hyperparameters

**Decision:** `block_size=6`, `embedding_dim=32`, `n_heads=2`, `n_layers=2`, `learning_rate=1e-3`, 1000 steps, batch size 16.

**Why:**
- A context of 6 words is enough for the short training sentences.
- 32 dimensions split across 2 heads gives 16 dimensions per head, which divides evenly.
- A learning rate of 1e-3 with AdamW is a common, safe starting point for small models.
- The result is about 30,000 parameters, small enough to train on any laptop.

**Trade-offs:** These values were chosen for speed and clarity, not tuned. No experiments compare alternatives.

## 5. Pre-LayerNorm transformer block with residual connections

**Decision:** Each block computes `x = x + attention(LayerNorm(x))`, then `x = x + feedforward(LayerNorm(x))`.

**Why:** Residual connections let information and gradients flow past each sub-layer, and normalizing before each sub-layer (the GPT-2 layout) is generally more stable to train than the original post-normalization layout.

**Trade-offs:** None significant at this size; the original layout would also work here.

## 6. Learned position embeddings

**Decision:** Use `nn.Embedding(block_size, embedding_dim)` for positions and add it to the token embedding.

**Why:** Attention has no built-in sense of word order, so position information must be added. Learned embeddings are the simplest approach and match what GPT models do.

**Trade-offs:** The model can never handle a sequence longer than `block_size`, which is why `generate()` crops the context to the last 6 tokens.

## 7. Causal mask for attention

**Decision:** Register a lower-triangular matrix (`tril`) and set attention scores for future positions to negative infinity before the softmax.

**Why:** The model is trained to predict the next word at every position. If a position could look at later words, it could simply copy the answer. The mask forces it to use only the past.

## 8. Attention heads written separately and concatenated

**Decision:** `SelfAttentionHead` implements one head. `MultiHeadAttention` creates several in a list, concatenates their outputs, and applies a projection layer.

**Why:** It mirrors the explanation of multi-head attention one-to-one, so each step can be read and tested on its own.

**Trade-offs:**
- Looping over heads in Python is slower than one batched operation.
- The attention scores are divided by the square root of the **embedding size** (32). The original paper divides by the square root of the **head size** (16). Training still works, but the scores are scaled down more than intended.

## 9. Feed-forward network with a 4x hidden layer and ReLU

**Decision:** Two linear layers (32 → 128 → 32) with a ReLU in between.

**Why:** The 4x expansion is the standard ratio from the original transformer. ReLU is the simplest non-linearity to explain.

**Trade-offs:** GPT-2 and later models use GELU, which is smoother. There is also no dropout, which is fine for a model that is meant to memorize but would matter on a larger dataset.

## 10. Sampling the next word instead of picking the most likely

**Decision:** `generate()` uses `torch.multinomial` on the softmax probabilities.

**Why:** Always choosing the top word (greedy decoding) tends to loop on the same words. Sampling gives varied output and shows that the model outputs probabilities, not single answers.

**Trade-offs:** Output differs on every run, and there are no temperature or top-k controls to tune the randomness.

## 11. Code split across two files

**Decision:** Keep the transformer building blocks in `transformer_block.py` and everything else in `main.py`.

**Why:** The reusable architecture is separated from the data, training and generation script, and `main.py` stays focused on the pipeline.

**Trade-offs:** `main.py` still runs training as soon as it is imported. Wrapping it in `if __name__ == "__main__":` would let other scripts import `TinyGPT` safely.

## 12. Training on all the data, with no validation set

**Decision:** Sample training windows from the whole 125-token tensor and report only training loss.

**Why:** With so little text, setting aside a validation portion would leave almost nothing to learn from.

**Trade-offs:** The loss can only show that the model is memorizing. Judging real generalization needs more data and a held-out set, which is the most important next step.
