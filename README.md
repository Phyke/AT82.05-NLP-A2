# AT82.05-NLP-A2 - Language Model

- Name: Prombot Cherdchoo
- Student ID: st125923

## Development Environment
- Python 3.14.0
- To run the notebooks:
  ```bash
  git clone https://github.com/Phyke/AT82.05-NLP-A2.git
  cd AT82.05-NLP-A2
  uv sync --extra gpu
  ```
- Please note that `--extra gpu` installs the CUDA-enabled PyTorch build. Make sure your NVIDIA driver supports CUDA 13+, which you can verify with `nvidia-smi` (see the "CUDA Version" field).
- If your system does not have a compatible NVIDIA GPU, use `--extra cpu` instead.
- To run the web application, see the "Web Development" section below.

## Project Structure
```
AT82.05-NLP-A2/
├─ README.md                    # Project report and results summary
├─ pyproject.toml               # Top-level Python project configuration
├─ A2_Language_Model.pdf        # Report PDF
├─ app/                         # Streamlit demo app
│  ├─ README.md
│  ├─ pyproject.toml            # App dependencies/config
│  ├─ main.py                   # Streamlit entry point
│  └─ models/                   # Trained model assets used by the app
│     ├─ best_lstm_model.pth    # Copied from notebooks/models/
│     └─ vocab.json             # Copied from notebooks/models/
├─ assets/                      # Report assets (plots, screenshots)
└─ notebooks/                   # Experiment notebook and artifacts
   ├─ A2_Language_Model.ipynb
   ├─ utils.py                  # System config and env print helper
   └─ models/                   # Training artifacts and checkpoints
      ├─ best_lstm_model.pth    # Best model checkpoint
      ├─ training_history.json  # Training/validation loss and PPLX logs
      └─ vocab.json             # Vocabulary mapping
```

## Experimentation Setup
- Dataset: WikiText-103 (raw) using a 5% training subset and full validation split
- Tokenization: NLTK `word_tokenize`, white-space stripping, lowercasing
- Vocabulary: `min_freq = 5` (unknown tokens mapped to `<unk>`)
- Model: 2-layer LSTM language model
- Embedding Dimension: 1024
- Hidden Dimension: 1024
- Dropout: 0.65
- Sequence Length: 30
- Batch Size: 128
- Optimizer: Adam
- Learning Rate: 1e-3
- Gradient Clipping: 0.25
- Early Stopping Patience: 4
- Epochs: 20 (early stopping enabled)
- Hardware: Intel Core i7-11700, 16GB RAM, NVIDIA RTX 4070 12GB

## Experimentation Results
### Training Loss Plot
![Training and Validation Loss](assets/loss_pplx.png)

### Training Summary
| Metric                | Value       |
| --------------------- | ----------- |
| Final Training Loss   | 4.1110      |
| Final Training PPLX   | 61.0078     |
| Final Validation Loss | 4.5140      |
| Final Validation PPLX | 91.2881     |
| Total Training Time   | ~43 minutes |


## Web Development
- Technology Stack: Streamlit
- To run the web application (Note that this is a separate environment from the experimentation setup outside the `app/` folder):
  ```bash
  cd app
  uv sync --extra gpu
  uv run streamlit run main.py
  ```
- Go to the URL printed in the terminal (usually `http://localhost:8501`) to access the app.
- If you do not have a compatible NVIDIA GPU, replace `--extra gpu` with `--extra cpu`.

### Implementation Details
- First, the vocabulary and model are placed in `app/models/` for easy loading.
  - `app/models/best_lstm_model.pth`: PyTorch `state_dict` for the LSTM language model.
  - `app/models/vocab.json`: Vocabulary mapping with `word2idx` and `idx2word`.
- `load_vocab()` reads `vocab.json` and builds `word2idx` / `idx2word`.
- `load_model(device)` creates an `LSTMLanguageModel`, loads weights from `best_lstm_model.pth`, and switches to eval mode.
- If user presses "Generate", the app calls `generate_stream(...)`:
  - Input prompt is tokenized and converted to indices. Initial prompt is added to output immediately for responsiveness.
  - The prompt is tokenized and numericalized, fed into the model, sampling one token at a time. If the token is `<unk>`, it is resampled. Sampling continues until `max_new_tokens` is reached or `<eos>` is generated (if enabled).
  - The function uses a generator to yield one token at a time for streaming, while the normal return keyword would not allow.
  - This generator is consumed in the main app loop to update the UI live as tokens stream in.
- User can control inference settings:
  - Temperature
  - Max new tokens
  - Stop on `<eos>`
  - Seed for deterministic sampling

### Video Demo
![Streamlit App Demo](assets/web_demo.gif)

## Acknowledgements
- **LSTM (Original Paper):**
  Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735-1780. https://www.bioinf.jku.at/publications/older/2604.pdf

- **WikiText-103:**
  Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). Pointer Sentinel Mixture Models. *arXiv preprint arXiv:1609.07843*. https://arxiv.org/abs/1609.07843 (Dataset), https://blog.einstein.ai/the-wikitext-long-term-dependency-language-modeling-dataset/ (Project)
