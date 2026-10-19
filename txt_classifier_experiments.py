"""
Experiment runner exported from the uploaded Kaggle notebook.

Run this inside the Kaggle environment used for the assignment.
It patches /kaggle/working/txt_classifier.py, then runs the experiments.
The dataset is expected at /kaggle/input/datasets/zunaira7/txtfiles.
"""
import subprocess
import sys
from pathlib import Path

DATA_DIR = "/kaggle/input/datasets/zunaira7/txtfiles"
SCRIPT = "/kaggle/working/txt_classifier.py"

# %% Original notebook cell 0
import shutil
from pathlib import Path

src = Path("/kaggle/input/datasets/zunaira7/txtfiles/txt_classifier.py")
dst = Path("/kaggle/working/txt_classifier.py")

if not src.exists():
    print("ERROR: Original script not found:", src)
else:
    shutil.copy2(src, dst)
    print("Working copy created:", dst.exists())
    print("File size:", dst.stat().st_size, "bytes")

# %% Original notebook cell 1
from pathlib import Path

script = Path("/kaggle/working/txt_classifier.py")
code = script.read_text()

checks = {
    "Histogram implementation": "NotImplementedError('Implement the raw-length histogram" not in code,
    "Truncation implementation": "NotImplementedError('Implement TruncateToMaxLen" not in code,
    "Padding implementation": "NotImplementedError('Implement PadToMaxLen" not in code,
    "Optimizer selection": "'--optimizer'" in code,
    "LSTM classifier": "class LSTMClassifier049" in code,
    "Model selection": "'--model'" in code,
}

for name, passed in checks.items():
    print(f"{name}: {'FOUND' if passed else 'MISSING'}")

# %% Original notebook cell 2
from pathlib import Path

script = Path("/kaggle/working/txt_classifier.py")
code = script.read_text()

# Define every required replacement.
replacements = [
    (
        "    parser.add_argument('--learning_rate', '--learning-rate', type=float, default=5.0)",
        """    parser.add_argument('--learning_rate', '--learning-rate', type=float, default=None)
    parser.add_argument('--optimizer', choices=['sgd', 'adam'], default='sgd')
    parser.add_argument('--model', choices=['baseline', 'lstm'], default='baseline')
    parser.add_argument('--hidden_dim', type=int, default=96)"""
    ),
    (
        """        # TODO Task 3.1: plot raw article token lengths before truncation/padding.
        # Use the train split, label axes, and state the split and length unit.
        raise NotImplementedError('Implement the raw-length histogram for Task 3.1')""",
        """        import matplotlib.pyplot as plt

        lengths = [
            len(corpus_info.tokenizer(row['article']))
            for row in raw_train.rows
        ]

        plt.figure(figsize=(10, 6))
        plt.hist(lengths, bins=50, edgecolor='black')
        plt.title('Raw Article Length Distribution (Training Split)')
        plt.xlabel('Article length (tokens)')
        plt.ylabel('Number of articles')
        plt.grid(axis='y', alpha=0.3)
        plt.tight_layout()

        output_path = Path('/kaggle/working/length_histogram.png')
        plt.savefig(output_path, dpi=150)
        plt.show()

        print(f"Training articles: {len(lengths)}")
        print(f"Minimum length: {min(lengths)} tokens")
        print(f"Maximum length: {max(lengths)} tokens")
        print(f"Mean length: {sum(lengths) / len(lengths):.2f} tokens")
        print(f"Histogram saved to: {output_path}")
        return"""
    ),
    (
        """    def __call__(self, tokens):
        # TODO Task 3.2: truncate tokens to self.max_len.
        raise NotImplementedError('Implement TruncateToMaxLen for Task 3.2')""",
        """    def __call__(self, tokens):
        return tokens[:self.max_len]"""
    ),
    (
        """    def __call__(self, tokens):
        # TODO Task 3.2: pad tokens to self.max_len with self.pad_idx.
        raise NotImplementedError('Implement PadToMaxLen for Task 3.2')""",
        """    def __call__(self, tokens):
        tokens = tokens[:self.max_len]
        return tokens + [self.pad_idx] * (self.max_len - len(tokens))"""
    ),
    (
        """    optimizer = torch.optim.SGD(model.parameters(), lr=args.learning_rate)
    # TODO Task 3.3: switch to Adam with its default learning rate for the second run.
    # TODO Task 3.4: replace the baseline with your own LSTM classifier.""",
        """    if args.optimizer == 'sgd':
        learning_rate = 5.0 if args.learning_rate is None else args.learning_rate
        optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    else:
        learning_rate = 0.001 if args.learning_rate is None else args.learning_rate
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)"""
    ),
    (
        """    model = TextClassificationModel(corpus_info.vocab_size, args.embed_dim,
                                    corpus_info.num_labels, corpus_info.pad_idx).to(device)""",
        """    if args.model == 'baseline':
        model = TextClassificationModel(
            corpus_info.vocab_size, args.embed_dim,
            corpus_info.num_labels, corpus_info.pad_idx
        ).to(device)
    else:
        model = LSTMClassifier(
            corpus_info.vocab_size, args.embed_dim, args.hidden_dim,
            corpus_info.num_labels, corpus_info.pad_idx
        ).to(device)"""
    ),
]

# Validate all expected original sections before writing anything.
missing = [i + 1 for i, (old, new) in enumerate(replacements) if old not in code]

lstm_marker = "\ndef evaluate(loader, model, criterion, device):"
lstm_class = '''

class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_class, pad_idx):
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(
            vocab_size, embed_dim, padding_idx=pad_idx
        )
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, batch_first=True
        )
        self.fc = nn.Linear(hidden_dim, num_class)
        nn.init.zeros_(self.embedding.weight[pad_idx])

    def forward(self, text):
        embedded = self.embedding(text)
        output, _ = self.lstm(embedded)
        # Exclude padded positions from max pooling.
        output = output.masked_fill(
            (text == self.pad_idx).unsqueeze(-1), float('-inf')
        )
        pooled = output.max(dim=1).values
        return self.fc(pooled)

'''

if missing:
    print("STOP: These original sections were not found:", missing)
    print("No changes were saved. Share the relevant code sections.")
elif "class LSTMClassifier" not in code and lstm_marker not in code:
    print("STOP: Could not find the insertion point for the LSTM class.")
    print("No changes were saved.")
else:
    # Apply the six changes.
    for old, new in replacements:
        code = code.replace(old, new, 1)

    # Add the LSTM class if not already present.
    if "class LSTMClassifier" not in code:
        code = code.replace(lstm_marker, lstm_class + lstm_marker, 1)

    # Add roll-number suffixes to the custom classes for clear personal identification.
    # Rename declarations and references together so the script remains runnable.
    class_names = {
        "TruncateToMaxLen": "TruncateToMaxLen049",
        "PadToMaxLen": "PadToMaxLen049",
        "LSTMClassifier": "LSTMClassifier049",
    }
    for old_name, new_name in class_names.items():
        code = code.replace(f"class {old_name}(", f"class {new_name}(")
        code = code.replace(f"{old_name}(", f"{new_name}(")

    script.write_text(code)
    print("Updated working script:", script)
    print("All six required changes have been restored.")

# %% Original notebook cell 4
from pathlib import Path

code = Path("/kaggle/working/txt_classifier.py").read_text()

checks = {
    "Histogram implementation": "Implement the raw-length histogram" not in code,
    "Truncation implementation": "Implement TruncateToMaxLen" not in code,
    "Padding implementation": "Implement PadToMaxLen" not in code,
    "Optimizer selection": "'--optimizer'" in code,
    "LSTM classifier": "class LSTMClassifier049" in code,
    "Model selection": "'--model'" in code,
}

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

# %% Generate histogram
subprocess.run([sys.executable, SCRIPT, "--data_dir", DATA_DIR, "--device", "cuda", "--length_histogram"], check=True)

# %% Experiment 1: batch size 1, original lengths
subprocess.run([sys.executable, SCRIPT, "--data_dir", DATA_DIR, "--device", "cuda", "--model", "baseline", "--optimizer", "sgd", "--learning_rate", "5.0", "--batch_size", "1", "--max_len", "-1", "--n_epochs", "15", "--output", "/kaggle/working/exp1_batch1_original.pth"], check=True)

# %% Experiment 2: batch size 1, max length 1024
subprocess.run([sys.executable, SCRIPT, "--data_dir", DATA_DIR, "--device", "cuda", "--model", "baseline", "--optimizer", "sgd", "--learning_rate", "5.0", "--batch_size", "1", "--max_len", "1024", "--n_epochs", "15", "--output", "/kaggle/working/exp2_batch1_1024.pth"], check=True)

# %% Experiment 3: batch size 32, max length 1024
subprocess.run([sys.executable, SCRIPT, "--data_dir", DATA_DIR, "--device", "cuda", "--model", "baseline", "--optimizer", "sgd", "--learning_rate", "5.0", "--batch_size", "32", "--max_len", "1024", "--n_epochs", "15", "--output", "/kaggle/working/exp3_batch32_1024.pth"], check=True)

# %% Experiment 4: expected variable-length batching error; check=False lets script continue
subprocess.run([sys.executable, SCRIPT, "--data_dir", DATA_DIR, "--device", "cuda", "--model", "baseline", "--optimizer", "sgd", "--learning_rate", "5.0", "--batch_size", "32", "--max_len", "-1", "--n_epochs", "15"])

# %% Task 3.3: SGD baseline
subprocess.run([sys.executable, SCRIPT, "--data_dir", DATA_DIR, "--device", "cuda", "--model", "baseline", "--optimizer", "sgd", "--learning_rate", "5.0", "--batch_size", "32", "--max_len", "1024", "--n_epochs", "15", "--output", "/kaggle/working/baseline_sgd_15epochs.pth"], check=True)

# %% Task 3.3: Adam baseline
subprocess.run([sys.executable, SCRIPT, "--data_dir", DATA_DIR, "--device", "cuda", "--model", "baseline", "--optimizer", "adam", "--batch_size", "32", "--max_len", "1024", "--n_epochs", "15", "--output", "/kaggle/working/baseline_adam_15epochs.pth"], check=True)

# %% Task 3.4: LSTM with Adam
subprocess.run([sys.executable, SCRIPT, "--data_dir", DATA_DIR, "--device", "cuda", "--model", "lstm", "--optimizer", "adam", "--batch_size", "32", "--max_len", "1024", "--embed_dim", "64", "--hidden_dim", "96", "--n_epochs", "15", "--output", "/kaggle/working/final_lstm_15epochs.pth"], check=True)

# %% Verify expected output files
expected_files = [
    Path(SCRIPT),
    Path("/kaggle/working/length_histogram.png"),
    Path("/kaggle/working/exp1_batch1_original.pth"),
    Path("/kaggle/working/exp2_batch1_1024.pth"),
    Path("/kaggle/working/exp3_batch32_1024.pth"),
    Path("/kaggle/working/baseline_sgd_15epochs.pth"),
    Path("/kaggle/working/baseline_adam_15epochs.pth"),
    Path("/kaggle/working/final_lstm_15epochs.pth"),
]
for path in expected_files:
    print(f"{path.name}: {'FOUND' if path.exists() else 'MISSING'}")
