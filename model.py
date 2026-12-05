"""
Model architectures for the hybrid bot detector (Keras functional API).

The hybrid model has two inputs:
  1. text_input -- a tweet turned into a fixed-length sequence of integer
     token IDs (done by a TextVectorization layer in train.py)
  2. meta_input -- the scaled numeric account features

Each input goes through its own "branch", the two branch outputs are
concatenated, and a small classifier head outputs a 2-class softmax
(P(human), P(bot)).

The baseline models reuse the exact same branches, so comparing them
with the hybrid shows how much each input type contributes on its own.

Usage:
    from model import build_hybrid_model
    model = build_hybrid_model(vocab_size=10000, seq_len=60, n_meta_features=6)
"""

import keras
from keras import layers


def build_text_branch(text_input, vocab_size, embed_dim=64, lstm_units=64):
    # Embedding: turns each token ID into a learned 64-dim vector.
    # mask_zero=True tells later layers to ignore the 0s used as padding
    # for tweets shorter than the sequence length.
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim,
                         mask_zero=True, name="embedding")(text_input)

    # LSTM: reads the word vectors in order and summarises the whole
    # tweet into a single 64-dim vector (its final hidden state).
    x = layers.LSTM(lstm_units, name="lstm")(x)

    # Dropout: randomly zeroes 30% of values during training only,
    # which discourages the network from memorising the training set.
    x = layers.Dropout(0.3, name="text_dropout")(x)
    x = layers.Dense(32, activation="relu", name="text_dense")(x)
    return x


def build_meta_branch(meta_input):
    # Plain fully-connected (Dense) layers for the numeric features.
    x = layers.Dense(32, activation="relu", name="meta_dense_1")(meta_input)
    x = layers.Dropout(0.2, name="meta_dropout")(x)
    x = layers.Dense(16, activation="relu", name="meta_dense_2")(x)
    return x


def build_head(x):
    # Shared classifier head. Softmax over 2 units outputs two probabilities
    # that add up to 1: column 0 = P(human), column 1 = P(bot).
    x = layers.Dense(32, activation="relu", name="head_dense")(x)
    x = layers.Dropout(0.3, name="head_dropout")(x)
    return layers.Dense(2, activation="softmax", name="class_probabilities")(x)


def compile_model(model, learning_rate=1e-3):
    # sparse_categorical_crossentropy works with a softmax output and plain
    # integer labels (0 = human, 1 = bot), so the labels need no one-hot step.
    # AUC is computed afterwards with scikit-learn on the test predictions.
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_hybrid_model(vocab_size, seq_len, n_meta_features):
    # keras.Input declares the shape of one example (batch size excluded).
    text_input = keras.Input(shape=(seq_len,), dtype="int64", name="text_input")
    meta_input = keras.Input(shape=(n_meta_features,), name="meta_input")

    text_features = build_text_branch(text_input, vocab_size)
    meta_features = build_meta_branch(meta_input)

    # Concatenate: glue the 32 text values and 16 metadata values into one
    # 48-value vector so the head can learn from both together.
    combined = layers.Concatenate(name="concat")([text_features, meta_features])
    output = build_head(combined)

    model = keras.Model(inputs=[text_input, meta_input], outputs=output,
                        name="hybrid_bot_detector")
    return compile_model(model)


def build_text_only_model(vocab_size, seq_len):
    # Baseline (b): text branch + the same head, no metadata.
    text_input = keras.Input(shape=(seq_len,), dtype="int64", name="text_input")
    output = build_head(build_text_branch(text_input, vocab_size))
    model = keras.Model(inputs=text_input, outputs=output, name="text_only_lstm")
    return compile_model(model)


def build_meta_only_model(n_meta_features):
    # Baseline (a): metadata branch + the same head, no text.
    meta_input = keras.Input(shape=(n_meta_features,), name="meta_input")
    output = build_head(build_meta_branch(meta_input))
    model = keras.Model(inputs=meta_input, outputs=output, name="meta_only_mlp")
    return compile_model(model)


if __name__ == "__main__":
    # Quick check: build the hybrid model and print its layers and shapes.
    build_hybrid_model(vocab_size=10000, seq_len=60, n_meta_features=6).summary()
