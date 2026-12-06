# Build a Mini GPT From Scratch with PyTorch

A tiny GPT-style language model that learns to predict the next word, written from scratch in PyTorch. It covers the whole pipeline in roughly 140 lines of code (plus detailed learning comments): **dataset → tokenization → model → training → text generation**.

It is a learning project, not a useful chatbot. The model has about 30,000 parameters and trains on 15 short sentences, so the goal is to understand every moving part of a transformer: attention, residual connections, layer norm, embeddings and the training loop.

## Demo

Training for 1,000 steps is quick on a CPU (roughly 5 to 10 seconds in test runs). Output from one run:

```text
Step 0, Loss: 4.5550
Step 100, Loss: 2.0386
Step 200, Loss: 0.7644
Step 300, Loss: 0.3592
Step 400, Loss: 0.2702
Step 500, Loss: 0.2805
Step 600, Loss: 0.1619
Step 700, Loss: 0.1917
Step 800, Loss: 0.2065
Step 900, Loss: 0.1851
Hi my name is other side. <END> Hi my name is Arman<END> is not gold. <END> The pen is mightier than
```

The last line is the model's generation. It starts from the prompt word `Hi` and generates 20 more words. Because the model was trained on only 15 sentences, it mostly stitches together fragments it has memorized (see [Limitations](#limitations)).

## How it works

```mermaid
flowchart LR
    A[15 sentences] --> B[Add END token to each]
    B --> C[Split on spaces: 81 word vocabulary]
    C --> D[Tensor of 125 token IDs]
    D --> E[Random batches: 16 windows of 6 tokens]
    E --> F[TinyGPT]
    F --> G[Cross-entropy loss and AdamW update]
    G -->|repeat 1000 times| E
    F --> H[generate: sample the next word, repeat]
```

**Data and tokenizer.** Each sentence gets an `<END>` marker so the model can learn where sentences stop. The text is split on whitespace into 81 unique "words", and each word gets an integer ID. The 125 IDs form one long tensor. Training samples random windows of 6 tokens (`x`) and the same windows shifted by one (`y`), so at every position the model learns to predict the next word.

**Model.** `TinyGPT` follows the GPT design:

```mermaid
flowchart TB
    IDs[Token IDs] --> TE[Token embedding]
    IDs --> PE[Position embedding]
    TE --> SUM[Add together]
    PE --> SUM
    SUM --> BLK[Transformer block x 2]
    BLK --> LN[Final LayerNorm]
    LN --> HEAD[Linear layer: 81 scores]
    HEAD --> OUT[Softmax: next-word probabilities]
```

Each transformer block (`transformer_block.py`) applies LayerNorm, then multi-head self-attention, then adds the result back to its input (a residual connection). It then repeats the same pattern with a feed-forward network. Attention is *causal*: a triangular mask stops each position from looking at later words, so the model can only use the past to predict the future.

**Generation.** `generate()` feeds the last 6 tokens into the model, turns the scores for the final position into probabilities, samples one word, appends it, and repeats.

### Configuration

| Setting | Value | Meaning |
|---|---|---|
| `block_size` | 6 | Context window: how many previous words the model sees |
| `embedding_dim` | 32 | Size of each word's vector |
| `n_heads` | 2 | Attention heads per block (16 dimensions each) |
| `n_layers` | 2 | Number of transformer blocks |
| `learning_rate` | 1e-3 | AdamW step size |
| `epochs` | 1000 | Number of training steps (see [Limitations](#limitations)) |
| batch size | 16 | Windows per step (default of `get_batch`) |
| Vocabulary | 81 words | Unique whitespace-separated tokens |
| Parameters | 30,737 | Total trainable weights |

## Repository structure

```text
.
├── main.py                # data, tokenizer, TinyGPT model, training loop, generation
├── transformer_block.py   # SelfAttentionHead, MultiHeadAttention, FeedForward, Block
├── docs/
│   ├── decisions.md       # why the project is built the way it is
│   └── loss_curve.png     # training loss chart used below
└── README.md
```

## Quickstart

You need a recent Python 3 (3.10 or newer is safest) and a few hundred MB of free disk space for PyTorch. No GPU is required.

```powershell
# 1. Get the code
git clone https://github.com/happyarmandas/Build-a-Mini-GPT-From-Scratch-with-PyTorch.git
cd Build-a-Mini-GPT-From-Scratch-with-PyTorch

# 2. Create and activate a virtual environment
py -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Install PyTorch
py -m pip install torch

# 4. Train the model and generate text
python main.py
```

Notes:

- On macOS or Linux, use `python3 -m venv .venv`, `source .venv/bin/activate` and `python3 main.py`.
- If PowerShell refuses to activate the environment, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and try again.
- In VS Code, install the Python extension and choose the `.venv` interpreter (bottom-right corner) before pressing Run.
- `main.py` and `transformer_block.py` must be in the same folder.
- Nothing is saved between runs: every run trains from scratch.

### Try your own changes

- **Different prompt:** change `"Hi"` in `wordtoidx["Hi"]` near the bottom of `main.py`. The word must appear in the training text, or Python raises a `KeyError`.
- **Your own data:** edit the `dataset` list at the top of `main.py`.
- **Bigger or smaller model:** change `embedding_dim`, `n_heads` and `n_layers`. `embedding_dim` must be divisible by `n_heads`.

## Results

Training loss printed every 100 steps in three separate runs of the unmodified code. No random seed is set, so every run differs slightly.

| Step | Run 1 | Run 2 | Run 3 |
|---:|---:|---:|---:|
| 0 | 4.5550 | 4.5504 | 4.5808 |
| 100 | 2.0386 | 2.2035 | 2.3338 |
| 200 | 0.7644 | 0.8627 | 0.8704 |
| 300 | 0.3592 | 0.4377 | 0.3719 |
| 400 | 0.2702 | 0.1645 | 0.1734 |
| 500 | 0.2805 | 0.1710 | 0.1925 |
| 600 | 0.1619 | 0.2488 | 0.1768 |
| 700 | 0.1917 | 0.1803 | 0.1344 |
| 800 | 0.2065 | 0.2735 | 0.1585 |
| 900 | 0.1851 | 0.1445 | 0.1335 |

![Training loss over 1000 steps for three runs](docs/loss_curve.png)

**What the numbers show**

- Loss starts at about 4.5, close to the 4.39 you would get by guessing uniformly among 81 words (ln 81). So the untrained model knows nothing, as expected.
- It drops below 1.0 within 200 steps and settles around 0.13 to 0.27. The remaining wobble comes from the loss being measured on one random batch each time.
- A low loss here mostly means **memorization**, not understanding. The model is evaluated on the same 15 sentences it trains on, and 1,000 steps of 16 windows is roughly 770 passes over a 125-token corpus.

**Sample generations** (prompt `Hi`, 20 new words, three runs):

```text
Hi my name is other side. <END> Hi my name is Arman<END> is not gold. <END> The pen is mightier than
Hi my box with five dozen liquor jugs. <END> Sphinx of black quartz, judge my vow. <END> A journey of a
Hi my vow. <END> A journey of a thousand miles jumps over the lazy dog. <END> Pack my box with five
```

Every generated sentence is made of fragments from the training data, joined wherever the 6-word context allowed it. Locally the text looks fluent (`Sphinx of black quartz, judge my vow.`), but the model does not reliably recall the one sentence that starts with the prompt: after `Hi my`, only run 1 continued with `name is`, while the other two jumped to different sentences. That is what you would expect from a model this small trained on 15 sentences.

## Design decisions

The short version:

- **Word-level tokenizer** with a hand-built vocabulary, so every step stays visible.
- **`<END>` token** after each sentence to teach sentence boundaries.
- **Pre-LayerNorm blocks with residual connections**, as in GPT-2, which trains more stably than the original post-LN layout.
- **Learned position embeddings** instead of fixed sine waves, which is simpler and matches GPT.
- **Attention in its own file**, so each component can be read and tested in isolation.

The reasoning and trade-offs behind each choice are in [docs/decisions.md](docs/decisions.md).

## Limitations

This is an honest list of what the project does not do, and what a reader should not conclude from the results.

- **Tiny corpus.** 15 sentences and 125 tokens. The model memorizes rather than generalizes, so it cannot write new sentences about topics outside its data.
- **No validation split.** Loss is measured on training data only, so overfitting cannot be detected.
- **Naive tokenizer.** Splitting on whitespace leaves punctuation attached to words (`dog.` and `dog` are different tokens). Unknown words are impossible: prompting with a word outside the training text raises a `KeyError`. Because the last sentence has no trailing space, `Arman<END>` becomes one separate token, which is visible in the sample output above.
- **Basic generation.** It always produces exactly 20 new words, does not stop at `<END>`, and has no temperature or top-k controls.
- **Not reproducible.** No random seed is set, and the logged loss is for a single random batch, so it is noisy.
- **`epochs` is really steps.** The variable counts mini-batch updates, not passes over the dataset.
- **No saved model.** Weights are not saved, and training runs as soon as `main.py` is imported (there is no `if __name__ == "__main__":` guard).
- **Simplified architecture.** There is no dropout, attention heads run in a Python loop rather than in one batched operation, and the attention scores are scaled by the square root of the embedding size (32) rather than the per-head size (16) used in the original paper.
- **CPU only.** The code does not select a GPU device.
- **Not a language-understanding system.** With about 30,000 parameters, this is a teaching tool.

## Next steps

- Set a random seed, add a train/validation split, and report validation loss.
- Switch to character-level or byte-pair-encoding (BPE) tokenization so any text can be handled.
- Train on a larger text, such as a public-domain book.
- Save and load checkpoints, and move training under `if __name__ == "__main__":`.
- Add temperature and top-k sampling, and stop generation at `<END>`.
- Add dropout, use the per-head size in attention scaling, and compare with a batched attention implementation.
- Add a few unit tests (for example, that the causal mask blocks future tokens and that output shapes are correct).

## Acknowledgements

- Vaswani et al., ["Attention Is All You Need"](https://arxiv.org/abs/1706.03762) (2017), the paper that introduced the transformer.
- Radford et al., ["Language Models are Unsupervised Multitask Learners"](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) (2019), the GPT-2 paper, which the pre-LayerNorm block layout follows.
- [PyTorch](https://pytorch.org/) and its documentation.
- Built and run in Visual Studio Code.

<Build a Mini GPT From Scratch with PyTorch | Step-by-Step LLM Tutorial by Code With Aarohi: https://www.youtube.com/watch?v=5BQZEQUL9-k>
