"""
Train and evaluate the hybrid (text + metadata) bot detector, plus three
baselines, on every row of the dataset that has a generated tweet.

Run from the project folder:
    python3 train.py

Outputs:
    models/   -- trained hybrid model, scaler, text vectorizer, preprocessing config
    results/  -- training curves, confusion matrix, band results and comparison table
"""

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

# Hide any GPU before TensorFlow starts: CPU-only runs are easier to make
# reproducible. This must happen before tensorflow/keras are imported.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # hide TensorFlow's info-level log spam

import joblib
import matplotlib
matplotlib.use("Agg")  # draw plots to files without needing a display window
import matplotlib.pyplot as plt
import tensorflow as tf
import keras
from keras import layers
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)

from clean_data import load_and_validate
from feature_engineering import add_features
from scale_features import scale_features
from split_data import split_data
from model import build_hybrid_model, build_meta_only_model, build_text_only_model

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
PROJECT_FOLDER = Path(__file__).resolve().parent
# Point these at a combined CSV later. DATA_PATH needs the original columns;
# TWEETS_PATH needs row_index, User ID, Bot Label, Tweet. Only rows listed in
# TWEETS_PATH are used for training.
DATA_PATH = PROJECT_FOLDER / "data" / "bot_detection_data.csv"
TWEETS_PATH = PROJECT_FOLDER / "generated_tweets.csv"
MODELS_DIR = PROJECT_FOLDER / "models"
RESULTS_DIR = PROJECT_FOLDER / "results"

VOCAB_SIZE = 10000    # keep the 10,000 most frequent words (others -> [UNK])
SEQ_LEN = 60          # every tweet is padded/cut to exactly 60 tokens
EPOCHS = 30
BATCH_SIZE = 32
SEED = 42

# Metadata features in a fixed order. The website must send them in this order.
META_COLS = [
    "Follower Count",
    "Retweet Count",
    "Mention Count",
    "Verified",
    "account_age_days",
    "retweet_follower_ratio",
]

# Probability bands
BOT_THRESHOLD = 0.7    # p >= 0.7  -> likely bot
HUMAN_THRESHOLD = 0.3  # p <= 0.3  -> likely human; anything between -> suspicious

# Plot colours (train vs validation, chart text)
TRAIN_COLOR = "#2a78d6"
VAL_COLOR = "#eb6834"
TEXT_COLOR = "#0b0b0b"
MUTED_TEXT = "#52514e"


def set_seeds(seed=SEED):
    # Seeds Python, NumPy and TensorFlow random generators in one call, so
    # weight initialisation, dropout and shuffling are the same every run.
    keras.utils.set_random_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
# Step 1: load data and swap in the generated tweets
# ---------------------------------------------------------------------------
def load_data():
    full = load_and_validate(DATA_PATH)
    tweets = pd.read_csv(TWEETS_PATH)

    # Basic checks on the tweets file itself.
    if tweets["row_index"].duplicated().any():
        raise ValueError(f"{TWEETS_PATH.name} has duplicate row_index values")
    out_of_range = ~tweets["row_index"].between(0, len(full) - 1)
    if out_of_range.any():
        raise ValueError(f"{TWEETS_PATH.name} has {int(out_of_range.sum())} row_index values "
                         f"outside 0-{len(full) - 1}")
    blank = tweets["Tweet"].isna() | (tweets["Tweet"].astype(str).str.strip() == "")
    if blank.any():
        raise ValueError(f"{TWEETS_PATH.name} has {int(blank.sum())} empty tweets, "
                         f"e.g. row_index {tweets.loc[blank, 'row_index'].head(5).tolist()}")

    # Keep ONLY the rows that have a generated tweet. The other rows still
    # hold the original random filler text, so they are never used.
    tweets = tweets.sort_values("row_index").reset_index(drop=True)
    df = full.loc[tweets["row_index"]].copy()

    # Every row must agree on User ID and Bot Label before we trust the merge.
    mismatch = ((df["User ID"].to_numpy() != tweets["User ID"].to_numpy())
                | (df["Bot Label"].to_numpy() != tweets["Bot Label"].to_numpy()))
    if mismatch.any():
        bad_rows = tweets.loc[mismatch, "row_index"].head(10).tolist()
        raise ValueError(f"{int(mismatch.sum())} rows in {TWEETS_PATH.name} do not match "
                         f"{DATA_PATH.name} on User ID / Bot Label, e.g. row_index {bad_rows}")

    df["Tweet"] = tweets["Tweet"].to_numpy()

    # Verified is True/False in the CSV; the model needs numbers (1/0).
    df["Verified"] = df["Verified"].astype(int)
    print(f"\nUsing {len(df):,} rows with generated tweets "
          f"(row_index {df.index.min()}-{df.index.max()})")
    return df


# ---------------------------------------------------------------------------
# Step 3: preprocessing fitted on TRAIN only
# ---------------------------------------------------------------------------
def fit_text_vectorizer(train_text):
    # TextVectorization lowercases, strips punctuation, splits on spaces,
    # and maps each word to an integer ID. adapt() builds the vocabulary,
    # and we only show it training tweets so val/test words stay "unseen".
    vectorizer = layers.TextVectorization(
        max_tokens=VOCAB_SIZE,
        output_mode="int",
        output_sequence_length=SEQ_LEN,
    )
    vectorizer.adapt(train_text)
    return vectorizer


def vectorize(vectorizer, text_series):
    # Turn a column of strings into a (n_rows, 60) array of token IDs.
    return vectorizer(tf.constant(text_series.tolist())).numpy()


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def compute_metrics(name, y_true, probs):
    # probs is P(bot) for each row. Default decision threshold 0.5.
    preds = (probs >= 0.5).astype(int)
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, preds),
        "precision": precision_score(y_true, preds, zero_division=0),
        "recall": recall_score(y_true, preds, zero_division=0),
        "f1": f1_score(y_true, preds, zero_division=0),
        "auc": roc_auc_score(y_true, probs),
    }


def print_confusion_matrix(name, y_true, probs):
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1])
    print(f"\nCONFUSION MATRIX -- {name} (rows = actual, cols = predicted)")
    print(pd.DataFrame(cm, index=["actual human", "actual bot"],
                       columns=["pred human", "pred bot"]))
    return cm


def save_confusion_matrix(cm, prefix, title):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(cm, cmap="Blues")  # single hue: darker = more rows
    labels = ["human", "bot"]
    ax.set_xticks([0, 1], labels=labels)
    ax.set_yticks([0, 1], labels=labels)
    ax.set_xlabel("Predicted", color=MUTED_TEXT)
    ax.set_ylabel("Actual", color=MUTED_TEXT)
    ax.set_title(title, color=TEXT_COLOR)
    # write the count in each cell, white on dark cells so it stays readable
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() / 2
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=14,
                    color="white" if dark else TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    path = RESULTS_DIR / f"{prefix}_confusion_matrix.png"
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"Saved {path.relative_to(PROJECT_FOLDER)}")


def band_report(y_true, probs):
    # Put each test row into one of three bands based on P(bot).
    bands = np.where(probs >= BOT_THRESHOLD, "likely bot",
                     np.where(probs <= HUMAN_THRESHOLD, "likely human", "suspicious"))
    y_true = np.asarray(y_true)

    rows = []
    for band, actual_label in [("likely bot", 1), ("likely human", 0), ("suspicious", None)]:
        mask = bands == band
        row = {"band": band, "count": int(mask.sum()), "share": mask.mean()}
        # Accuracy inside a confident band = fraction whose true label
        # matches the band (e.g. "likely bot" rows that really are bots).
        if actual_label is not None and mask.any():
            row["accuracy_in_band"] = (y_true[mask] == actual_label).mean()
        else:
            row["accuracy_in_band"] = np.nan
        rows.append(row)

    # Combined accuracy over both confident bands (all non-suspicious rows).
    confident = bands != "suspicious"
    if confident.any():
        confident_preds = (probs[confident] >= BOT_THRESHOLD).astype(int)
        combined_acc = (confident_preds == y_true[confident]).mean()
    else:
        combined_acc = np.nan
    rows.append({"band": "both confident bands", "count": int(confident.sum()),
                 "share": confident.mean(), "accuracy_in_band": combined_acc})
    return pd.DataFrame(rows)


def save_training_curves(history, prefix, title):
    # history.history is a dict like {"loss": [...], "val_loss": [...], ...}
    # with one value per epoch.
    for metric, ylabel in [("loss", "Cross-entropy loss"), ("accuracy", "Accuracy")]:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        epochs = range(1, len(history.history[metric]) + 1)
        ax.plot(epochs, history.history[metric], label="train", color=TRAIN_COLOR, linewidth=2)
        ax.plot(epochs, history.history[f"val_{metric}"], label="validation", color=VAL_COLOR, linewidth=2)
        best = epoch_summary(history)["best_epoch"]
        ax.axvline(best, color=MUTED_TEXT, linewidth=1, linestyle="--")
        ax.annotate(f"best epoch {best}", xy=(best, 1), xycoords=("data", "axes fraction"),
                    xytext=(4, -14), textcoords="offset points", color=MUTED_TEXT, fontsize=9)
        ax.set_xlabel("Epoch", color=MUTED_TEXT)
        ax.set_ylabel(ylabel, color=MUTED_TEXT)
        ax.set_title(f"{title}: {metric} (train vs validation)", color=TEXT_COLOR)
        ax.legend(frameon=False)
        ax.grid(alpha=0.25)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        fig.tight_layout()
        path = RESULTS_DIR / f"{prefix}_{metric}.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        print(f"Saved {path.relative_to(PROJECT_FOLDER)}")


def epoch_summary(history):
    # EarlyStopping restores the epoch with the lowest validation loss.
    val_loss = history.history["val_loss"]
    return {"best_epoch": int(np.argmin(val_loss)) + 1, "epochs_run": len(val_loss)}


def train_keras_model(model, x_train, y_train, x_val, y_val):
    # EarlyStopping watches validation loss after every epoch. If it hasn't
    # improved for 5 epochs, training stops and the weights from the best
    # epoch are restored (so we keep the best model, not the last one).
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
    )
    history = model.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stop],
        verbose=2,  # one line per epoch
    )
    return history


def bot_probability(model, x):
    # The softmax output has two columns: [P(human), P(bot)]. Keep P(bot).
    return model.predict(x, verbose=0)[:, 1]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main():
    set_seeds()
    tf.config.experimental.enable_op_determinism()  # deterministic TF ops
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # Step 1: load the rows that have generated tweets
    df = load_data()

    # Step 2: split BEFORE fitting or computing anything from the data
    train_df, val_df, test_df = split_data(df)
    print(f"SPLIT SIZES  train={len(train_df)}  val={len(val_df)}  test={len(test_df)}")

    # Engineered features. Account age is measured from the newest
    # "Created At" in the TRAIN split only, and the same date is reused for
    # val/test (and saved so the website can do the same).
    reference_date = pd.to_datetime(train_df["Created At"], errors="coerce").max()
    train_df = add_features(train_df, reference_date)
    val_df = add_features(val_df, reference_date)
    test_df = add_features(test_df, reference_date)

    # Step 3a: scale metadata -- fit on train, only transform val/test
    train_scaled, scaler = scale_features(train_df, META_COLS)
    x_meta_train = train_scaled[META_COLS].to_numpy(dtype="float32")
    x_meta_val = scaler.transform(val_df[META_COLS]).astype("float32")
    x_meta_test = scaler.transform(test_df[META_COLS]).astype("float32")

    # Step 3b: text vectorizer -- adapt on train tweets only
    vectorizer = fit_text_vectorizer(train_df["Tweet"].tolist())
    x_text_train = vectorize(vectorizer, train_df["Tweet"])
    x_text_val = vectorize(vectorizer, val_df["Tweet"])
    x_text_test = vectorize(vectorizer, test_df["Tweet"])
    print(f"Vocabulary size learned from train tweets: {vectorizer.vocabulary_size()}")

    # Labels stay as plain 0/1 integers (sparse_categorical_crossentropy).
    y_train = train_df["Bot Label"].to_numpy()
    y_val = val_df["Bot Label"].to_numpy()
    y_test = test_df["Bot Label"].to_numpy()

    # Vocabulary may be smaller than 10,000; the Embedding only needs as
    # many rows as there are token IDs.
    vocab_size = vectorizer.vocabulary_size()
    results, epochs, bands = [], {}, []

    def record(name, probs):
        results.append(compute_metrics(name, y_test, probs))
        band = band_report(y_test, probs)
        band.insert(0, "model", name)
        bands.append(band)

    # Step 4: hybrid model
    print("\n=== TRAINING HYBRID MODEL ===")
    set_seeds()
    hybrid = build_hybrid_model(vocab_size, SEQ_LEN, len(META_COLS))
    hybrid.summary()
    history = train_keras_model(
        hybrid,
        [x_text_train, x_meta_train], y_train,
        [x_text_val, x_meta_val], y_val,
    )
    save_training_curves(history, "hybrid", "Hybrid")
    epochs["Hybrid (text + metadata)"] = epoch_summary(history)
    hybrid_probs = bot_probability(hybrid, [x_text_test, x_meta_test])
    record("Hybrid (text + metadata)", hybrid_probs)

    # Step 5: baselines on the same split
    print("\n=== TRAINING BASELINE (a): METADATA-ONLY MLP ===")
    set_seeds()
    meta_mlp = build_meta_only_model(len(META_COLS))
    history = train_keras_model(meta_mlp, x_meta_train, y_train, x_meta_val, y_val)
    save_training_curves(history, "meta_mlp", "Metadata-only MLP")
    epochs["(a) Metadata-only MLP"] = epoch_summary(history)
    meta_probs = bot_probability(meta_mlp, x_meta_test)
    record("(a) Metadata-only MLP", meta_probs)

    print("\n=== TRAINING BASELINE (b): TEXT-ONLY LSTM ===")
    set_seeds()
    text_lstm = build_text_only_model(vocab_size, SEQ_LEN)
    history = train_keras_model(text_lstm, x_text_train, y_train, x_text_val, y_val)
    save_training_curves(history, "text_lstm", "Text-only LSTM")
    epochs["(b) Text-only LSTM"] = epoch_summary(history)
    text_probs = bot_probability(text_lstm, x_text_test)
    record("(b) Text-only LSTM", text_probs)

    print("\n=== TRAINING BASELINE (c): LOGISTIC REGRESSION ON METADATA ===")
    logreg = LogisticRegression(max_iter=1000, random_state=SEED)
    logreg.fit(x_meta_train, y_train)
    logreg_probs = logreg.predict_proba(x_meta_test)[:, 1]
    record("(c) Logistic regression (metadata)", logreg_probs)

    # Step 6: evaluation on TEST
    print("\n" + "=" * 70)
    print(f"TEST SET RESULTS (n={len(y_test)}, threshold 0.5)")
    print("=" * 70)
    hybrid_cm = print_confusion_matrix("Hybrid", y_test, hybrid_probs)
    save_confusion_matrix(hybrid_cm, "hybrid", f"Hybrid: test confusion matrix (n={len(y_test)})")
    for name, probs in [("(a) Metadata-only MLP", meta_probs),
                        ("(b) Text-only LSTM", text_probs),
                        ("(c) Logistic regression", logreg_probs)]:
        print_confusion_matrix(name, y_test, probs)

    band_table = pd.concat(bands, ignore_index=True)
    print(f"\nPROBABILITY BANDS on P(bot) "
          f"(>= {BOT_THRESHOLD} likely bot, <= {HUMAN_THRESHOLD} likely human, else suspicious)")
    print(band_table.to_string(index=False, float_format="%.3f"))
    band_table.to_csv(RESULTS_DIR / "bands.csv", index=False, float_format="%.4f")

    comparison = pd.DataFrame(results).set_index("model")
    comparison = comparison.join(pd.DataFrame(epochs).T)  # logistic regression has no epochs
    comparison[["best_epoch", "epochs_run"]] = comparison[["best_epoch", "epochs_run"]].astype("Int64")
    comparison.insert(0, "test_rows", len(y_test))
    print("\nMODEL COMPARISON (test set)")
    print(comparison.to_string(float_format="%.3f"))
    comparison.to_csv(RESULTS_DIR / "comparison.csv", float_format="%.4f")

    # Step 7: save everything the website will need
    hybrid.save(MODELS_DIR / "hybrid_model.keras")
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

    # Save the vectorizer as its config + vocabulary (plain JSON). It can be
    # rebuilt later with TextVectorization.from_config + set_vocabulary.
    with open(MODELS_DIR / "text_vectorizer.json", "w") as f:
        json.dump({"config": vectorizer.get_config(),
                   "vocabulary": vectorizer.get_vocabulary()}, f)

    with open(MODELS_DIR / "preprocessing_config.json", "w") as f:
        json.dump({
            "meta_cols": META_COLS,
            "seq_len": SEQ_LEN,
            "account_age_reference_date": str(reference_date),
            "output": "softmax [P(human), P(bot)]; bot probability = column 1",
            "bot_threshold": BOT_THRESHOLD,
            "human_threshold": HUMAN_THRESHOLD,
            "rows_used": len(df),
            "split_sizes": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        }, f, indent=2)

    # Sanity check: reload the saved files and make sure they give the
    # same predictions, so we know the website can use them.
    reloaded_model = keras.models.load_model(MODELS_DIR / "hybrid_model.keras")
    reloaded_scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    with open(MODELS_DIR / "text_vectorizer.json") as f:
        saved = json.load(f)
    reloaded_vec = layers.TextVectorization.from_config(saved["config"])
    reloaded_vec.set_vocabulary(saved["vocabulary"])
    reloaded_probs = bot_probability(
        reloaded_model,
        [vectorize(reloaded_vec, test_df["Tweet"]),
         reloaded_scaler.transform(test_df[META_COLS]).astype("float32")],
    )
    assert np.allclose(reloaded_probs, hybrid_probs, atol=1e-5), "Reloaded model differs!"
    print(f"\nSaved model, scaler and vectorizer to {MODELS_DIR.relative_to(PROJECT_FOLDER)}/ "
          f"(reload check passed)")


if __name__ == "__main__":
    main()
