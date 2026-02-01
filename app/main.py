from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import streamlit as st
import torch
from nltk.tokenize import word_tokenize
from torch import Tensor, nn

if TYPE_CHECKING:
    from collections.abc import Generator


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
MODEL_PATH = MODEL_DIR / "best_lstm_model.pth"
VOCAB_PATH = MODEL_DIR / "vocab.json"
EMBEDDING_DIM = 1024
HIDDEN_DIM = 1024
NUM_LAYERS = 2


class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hid_dim: int, num_layers: int, dropout_rate: float) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hid_dim = hid_dim

        self.embedding = nn.Embedding(vocab_size, emb_dim)
        self.lstm = nn.LSTM(emb_dim, hid_dim, num_layers=num_layers, dropout=dropout_rate, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hid_dim, vocab_size)

    def init_hidden(self, batch_size: int, device: torch.device) -> tuple[Tensor, Tensor]:
        hidden = torch.zeros(self.num_layers, batch_size, self.hid_dim, device=device)
        cell = torch.zeros(self.num_layers, batch_size, self.hid_dim, device=device)
        return hidden, cell

    def forward(self, src: Tensor, hidden: tuple[Tensor, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        embedding = self.dropout(self.embedding(src))
        output, hidden = self.lstm(embedding, hidden)
        output = self.dropout(output)
        prediction = self.fc(output)
        return prediction, hidden


def tokenize(text: str) -> list[str]:
    normalized = text.strip().lower()
    return word_tokenize(normalized)


def detokenize(tokens: list[str]) -> str:
    text = ""
    no_space_before = {".", ",", "!", "?", ";", ":", "%", ")", "]", "}", "'", '"'}
    no_space_after = {"(", "[", "{"}
    for token in tokens:
        if not text:
            text = token
            continue
        if token in no_space_before or text[-1] in no_space_after:
            text += token
        else:
            text += f" {token}"
    return text


@st.cache_data(show_spinner=False)
def load_vocab() -> tuple[dict[str, int], dict[int, str]]:
    with VOCAB_PATH.open("r", encoding="utf-8") as f:
        vocab = json.load(f)
    word2idx = vocab["word2idx"]
    idx2word = {int(k): v for k, v in vocab["idx2word"].items()}
    return word2idx, idx2word


@st.cache_resource(show_spinner=False)
def load_model(device: torch.device) -> LSTMLanguageModel:
    state_dict = torch.load(MODEL_PATH, map_location=device)
    word2idx, _ = load_vocab()

    model = LSTMLanguageModel(
        vocab_size=len(word2idx),
        emb_dim=EMBEDDING_DIM,
        hid_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout_rate=0.0,
    ).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def sample_next_token(probs: Tensor, unk_idx: int) -> int:
    idx = torch.multinomial(probs, num_samples=1).item()
    while idx == unk_idx:
        idx = torch.multinomial(probs, num_samples=1).item()
    return idx


def generate_stream(
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    model: LSTMLanguageModel,
    word2idx: dict[str, int],
    idx2word: dict[int, str],
    device: torch.device,
    *,
    stop_on_eos: bool,
    seed: int | None,
) -> Generator[str]:
    if seed is not None:
        torch.manual_seed(seed)

    model.eval()
    tokens = tokenize(prompt)
    indices = [word2idx.get(t, word2idx["<unk>"]) for t in tokens]
    if not indices:  # Empty prompt
        indices = [word2idx.get("<eos>", 0)]
    hidden = model.init_hidden(batch_size=1, device=device)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            src = torch.tensor([indices], device=device)
            prediction, hidden = model(src, hidden)
            logits = prediction[:, -1, :]
            scaled = logits / temperature
            probs = torch.softmax(scaled, dim=-1)
            next_idx = sample_next_token(probs, word2idx["<unk>"])

            if stop_on_eos and next_idx == word2idx.get("<eos>"):
                break

            indices.append(next_idx)
            yield idx2word.get(next_idx, "<unk>")


def main() -> None:
    st.set_page_config(
        page_title="LSTM Language Model",
        layout="centered",
        page_icon="📝",
    )
    st.markdown(
        """
        <style>
        header {visibility: hidden; height: 0;}
        section.main > div {padding-top: 0rem;padding-bottom: 0rem;}
        .block-container {padding-top: 0.5rem; padding-left: 2rem; padding-right: 2rem;}
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("LSTM Language Model")
    st.caption("Generate streaming text with a PyTorch LSTM model.")

    if not MODEL_PATH.exists() or not VOCAB_PATH.exists():
        st.error("Model files are missing. Ensure best_lstm_model.pth and vocab.json exist in app/model/.")
        st.stop()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    word2idx, idx2word = load_vocab()
    model = load_model(device)

    with st.sidebar:
        st.subheader("Generation Settings")
        temperature = st.slider("Temperature", min_value=0.1, max_value=2.0, value=0.8, step=0.05)
        max_new_tokens = st.slider("Max new tokens", min_value=1, max_value=200, value=50, step=1)
        stop_on_eos = st.toggle("Stop on <eos>", value=True)
        seed_input = st.text_input("Seed (optional)", value="")
        seed = int(seed_input) if seed_input.strip().isdigit() else None
        st.caption(f"Device: {device}")
        st.caption(f"Vocab size: {len(word2idx):,}")

    prompt = st.text_area("Prompt", value="Once upon a time, there was a", height=10)

    if st.button("Generate", type="primary", use_container_width=True):
        output_box = st.empty()
        generated_tokens = tokenize(prompt)
        output_box.markdown(detokenize(generated_tokens))  # In case of weird spacing in prompt

        for token in generate_stream(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            model=model,
            word2idx=word2idx,
            idx2word=idx2word,
            device=device,
            stop_on_eos=stop_on_eos,
            seed=seed,
        ):
            generated_tokens.append(token)  # This list contains all generated tokens so far
            output_box.markdown(detokenize(generated_tokens))  # Rerender full text so far


if __name__ == "__main__":
    main()
