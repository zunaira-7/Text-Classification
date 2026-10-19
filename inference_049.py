"""
Standalone inference for the Task 3 text classifier (MSDS25049).

Usage:
  python inference_049.py --checkpoint final_lstm_15epochs.pth --text "Article text here"
  python inference_049.py --checkpoint final_lstm_15epochs.pth --file article.txt

Copy the selected .pth checkpoint into the same folder, or pass its full path.
Requires: torch
"""
import argparse
import re
import sys
from pathlib import Path

import torch
from torch import nn


def tokenize(text):
    """Match the tokenizer used by txt_classifier.py."""
    return re.findall(r"\w+|[^\w\s]", text.lower(), flags=re.UNICODE)


class TextClassificationModel049(nn.Module):
    """Baseline model used during training."""
    def __init__(self, vocab_size, embed_dim, num_class, pad_idx):
        super().__init__()
        self.embedding = nn.EmbeddingBag(
            vocab_size, embed_dim, mode="mean", padding_idx=pad_idx
        )
        self.fc = nn.Linear(embed_dim, num_class)

    def forward(self, text):
        return self.fc(self.embedding(text))


class LSTMClassifier049(nn.Module):
    """LSTM model used during training."""
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_class, pad_idx):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=pad_idx
        )
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_class)

    def forward(self, text):
        embedded = self.embedding(text)
        output, _ = self.lstm(embedded)
        output = output.masked_fill(
            (text == self.pad_idx).unsqueeze(-1), float("-inf")
        )
        pooled = output.max(dim=1).values
        return self.fc(pooled)


def load_model(checkpoint_path, device):
    # The checkpoint was created by this assignment's own training script.
    try:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
    except TypeError:  # Compatibility with older PyTorch versions
        checkpoint = torch.load(checkpoint_path, map_location=device)

    required = {"model_state_dict", "vocab", "pad_idx", "args"}
    missing = required - set(checkpoint)
    if missing:
        raise ValueError(
            "Checkpoint is missing expected fields: " + ", ".join(sorted(missing))
        )

    vocab = checkpoint["vocab"]
    pad_idx = int(checkpoint["pad_idx"])
    args = checkpoint["args"]
    model_type = args.get("model", "baseline")
    embed_dim = int(args.get("embed_dim", 64))
    num_class = 2

    if model_type == "lstm":
        hidden_dim = int(args.get("hidden_dim", 96))
        model = LSTMClassifier049(
            len(vocab), embed_dim, hidden_dim, num_class, pad_idx
        )
    else:
        model = TextClassificationModel049(
            len(vocab), embed_dim, num_class, pad_idx
        )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, vocab, pad_idx, args


def encode_text(text, vocab, pad_idx, max_len):
    tokens = tokenize(text)
    # Vocabulary indices: unknown tokens map to 0, as in the training code.
    token_ids = [vocab.get(token, 0) for token in tokens]

    if not token_ids:
        raise ValueError("The input article contains no tokens.")

    # Match training preprocessing: fixed-length truncation/padding when max_len > 0.
    if max_len != -1:
        token_ids = token_ids[:max_len]
        token_ids += [pad_idx] * (max_len - len(token_ids))

    return torch.tensor([token_ids], dtype=torch.long)


def predict(text, model, vocab, pad_idx, args, device):
    max_len = int(args.get("max_len", -1))
    input_ids = encode_text(text, vocab, pad_idx, max_len).to(device)

    with torch.no_grad():
        logits = model(input_ids)
        probabilities = torch.softmax(logits, dim=1)[0]
        predicted_index = int(probabilities.argmax().item())

    # The supplied dataset uses label_idx 0 = real and 1 = fake.
    labels = {0: "real", 1: "fake"}
    return labels[predicted_index], float(probabilities[predicted_index]), {
        labels[i]: float(probabilities[i]) for i in range(min(2, len(probabilities)))
    }


def print_prediction(article, checkpoint_path, device_choice=None):
    checkpoint_path = Path(checkpoint_path.strip().strip('"'))
    if not checkpoint_path.is_file():
        print(f"Checkpoint file not found: {checkpoint_path}")
        print("Place the .pth file in this folder or enter its full path.")
        return
    device = device_choice or ("cuda" if torch.cuda.is_available() else "cpu")
    model, vocab, pad_idx, training_args = load_model(checkpoint_path, device)
    label, confidence, probabilities = predict(
        article, model, vocab, pad_idx, training_args, device
    )
    print(f"\nPrediction: {label.upper()}")
    print(f"Predicted-class probability: {confidence:.4f}")
    print("Class probabilities:")
    print(f"  Real: {probabilities.get('real', 0.0):.4f}")
    print(f"  Fake: {probabilities.get('fake', 0.0):.4f}")
    print("\nNote: This is the model's prediction, not a factual verification.")


def interactive_mode():
    print("News Article Classifier (MSDS25049)")
    default_checkpoint = "final_lstm_15epochs.pth"
    checkpoint_path = input(
        f"Checkpoint path [press Enter for {default_checkpoint}]: "
    ).strip()
    if not checkpoint_path:
        checkpoint_path = default_checkpoint
    article = input("Paste the complete article on one line, then press Enter:\n").strip()
    if not article:
        print("No article text entered. Please run the program again and paste an article.")
        return
    try:
        print_prediction(article, checkpoint_path)
    except Exception as exc:
        print(f"Could not make a prediction: {exc}")


def main():
    # Running the file from VS Code without arguments opens interactive mode.
    if len(sys.argv) == 1:
        interactive_mode()
        return

    parser = argparse.ArgumentParser(
        description="Predict whether a news article is real or fake (roll no. 049)."
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to the trained .pth checkpoint.")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--text", help="Article text to classify.")
    input_group.add_argument("--file", help="UTF-8 .txt file containing one article.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default=None,
                        help="Defaults to CUDA when available, otherwise CPU.")
    args_cli = parser.parse_args()

    if args_cli.file:
        article_path = Path(args_cli.file)
        if not article_path.is_file():
            parser.error(f"Article file not found: {article_path}")
        article = article_path.read_text(encoding="utf-8")
    else:
        article = args_cli.text

    try:
        print_prediction(article, args_cli.checkpoint, args_cli.device)
    except Exception as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
