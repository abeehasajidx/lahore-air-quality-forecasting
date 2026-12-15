"""Deep-learning architectures. All share one interface:

    inputs : past (L, F_p) and future known covariates (H, F_f)
    output : (H, K) standardised concentrations - K pollutants forecast jointly (multi-task)

  lstm          stacked LSTM encoder + future-covariate branch
  gru           stacked GRU encoder + future-covariate branch
  cnn_lstm      dilated causal Conv1D feature extractor -> LSTM
  transformer   Transformer encoder (multi-head self-attention, learned positions)
  seq2seq_attn  LSTM encoder-decoder; the decoder reads the future weather hour by hour
                and attends (Luong) over all encoder states -> interpretable attention map

The training recipe (config.RECIPES) controls regularisation: Gaussian input noise and
channel dropout on both inputs, dropout in the head, AdamW weight decay.
"""
from __future__ import annotations

import keras
import numpy as np
from keras import layers

from . import config as C


@keras.saving.register_keras_serializable(package="smog")
class PositionalEmbedding(layers.Layer):
    """Adds a learned embedding of the time-step index to every token."""

    def __init__(self, length: int, dim: int, **kwargs):
        super().__init__(**kwargs)
        self.length, self.dim = length, dim
        self.pos = layers.Embedding(length, dim)

    def call(self, x):
        positions = keras.ops.arange(0, self.length)
        return x + self.pos(positions)

    def get_config(self):
        return {**super().get_config(), "length": self.length, "dim": self.dim}


def _inputs(lookback, n_past, horizon, n_future, r):
    """Raw inputs plus their regularised versions (noise/dropout are active only in training)."""
    past, fut = keras.Input((lookback, n_past), name="past"), keras.Input((horizon, n_future), name="future")
    p, f = past, fut
    if r["noise"]:
        p, f = layers.GaussianNoise(r["noise"])(p), layers.GaussianNoise(r["noise"])(f)
    if r["feature_dropout"]:
        p, f = layers.SpatialDropout1D(r["feature_dropout"])(p), layers.SpatialDropout1D(r["feature_dropout"])(f)
    return past, fut, p, f


def _future_branch(fut, units=64):
    z = layers.TimeDistributed(layers.Dense(16, activation="gelu"), name="future_proj")(fut)
    z = layers.Flatten()(z)
    return layers.Dense(units, activation="gelu", name="future_dense")(z)


def _head(context, fut, horizon, n_targets, dropout):
    z = layers.Concatenate()([context, _future_branch(fut)])
    z = layers.Dense(128, activation="gelu")(z)
    z = layers.Dropout(dropout)(z)
    z = layers.Dense(horizon * n_targets)(z)
    return layers.Reshape((horizon, n_targets), name="forecast")(z)


def build_lstm(lookback, n_past, horizon, n_future, n_targets, r, units=64):
    past, fut, p, f = _inputs(lookback, n_past, horizon, n_future, r)
    x = layers.LSTM(units, return_sequences=True)(p)
    x = layers.Dropout(r["dropout"])(x)
    x = layers.LSTM(units)(x)
    return keras.Model([past, fut], _head(x, f, horizon, n_targets, r["dropout"]), name="lstm")


def build_gru(lookback, n_past, horizon, n_future, n_targets, r, units=64):
    past, fut, p, f = _inputs(lookback, n_past, horizon, n_future, r)
    x = layers.GRU(units, return_sequences=True)(p)
    x = layers.Dropout(r["dropout"])(x)
    x = layers.GRU(units)(x)
    return keras.Model([past, fut], _head(x, f, horizon, n_targets, r["dropout"]), name="gru")


def build_cnn_lstm(lookback, n_past, horizon, n_future, n_targets, r, filters=64, units=64):
    past, fut, p, f = _inputs(lookback, n_past, horizon, n_future, r)
    x = p
    for rate in (1, 2, 4):               # receptive field grows to cover daily cycles
        x = layers.Conv1D(filters, 3, padding="causal", dilation_rate=rate, activation="gelu")(x)
        x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.LSTM(units)(x)
    return keras.Model([past, fut], _head(x, f, horizon, n_targets, r["dropout"]), name="cnn_lstm")


def _encoder_block(x, dim, heads, ff, dropout, i):
    a = layers.MultiHeadAttention(heads, dim // heads, dropout=dropout, name=f"mha_{i}")(x, x)
    x = layers.LayerNormalization(epsilon=1e-6)(x + a)
    g = layers.Dense(ff, activation="gelu")(x)
    g = layers.Dropout(dropout)(layers.Dense(dim)(g))
    return layers.LayerNormalization(epsilon=1e-6)(x + g)


def build_transformer(lookback, n_past, horizon, n_future, n_targets, r, dim=64, heads=4, ff=128, blocks=2):
    past, fut, p, f = _inputs(lookback, n_past, horizon, n_future, r)
    drop = r["dropout"] / 2               # attention layers are sensitive to heavy dropout
    x = PositionalEmbedding(lookback, dim)(layers.Dense(dim)(p))
    for i in range(blocks):
        x = _encoder_block(x, dim, heads, ff, drop, i)
    pooled = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), x[:, -1, :]])
    return keras.Model([past, fut], _head(pooled, f, horizon, n_targets, r["dropout"]), name="transformer")


def build_seq2seq_attn(lookback, n_past, horizon, n_future, n_targets, r, units=64):
    past, fut, p, f = _inputs(lookback, n_past, horizon, n_future, r)
    enc_seq, h, c = layers.LSTM(units, return_sequences=True, return_state=True, name="encoder")(p)
    dec_in = layers.Dense(units, activation="gelu", name="decoder_proj")(f)
    dec_seq = layers.LSTM(units, return_sequences=True, name="decoder")(dec_in, initial_state=[h, c])
    context, _ = layers.Attention(name="attention")([dec_seq, enc_seq], return_attention_scores=True)
    z = layers.Concatenate()([dec_seq, context, dec_in])
    z = layers.Dropout(r["dropout"])(layers.Dense(64, activation="gelu")(z))
    out = layers.Dense(n_targets, name="forecast")(z)          # (H, K)
    return keras.Model([past, fut], out, name="seq2seq_attn")


BUILDERS = {
    "lstm": build_lstm,
    "gru": build_gru,
    "cnn_lstm": build_cnn_lstm,
    "transformer": build_transformer,
    "seq2seq_attn": build_seq2seq_attn,
}
NICE = {"lstm": "LSTM", "gru": "GRU", "cnn_lstm": "CNN-LSTM", "transformer": "Transformer",
        "seq2seq_attn": "Seq2Seq + Attention", "persistence": "Persistence (24h mean)",
        "seasonal_naive": "Seasonal naive (yesterday)", "ridge": "Ridge regression",
        "gbm": "Gradient boosting", "ensemble": "Ensemble (top-3)"}


def _recipe(recipe) -> dict:
    """A recipe is a name from config.RECIPES or a dict of the same keys (used by tune.py)."""
    return C.RECIPES[recipe] if isinstance(recipe, str) else recipe


def build(name: str, lookback: int, n_past: int, horizon: int, n_future: int,
          n_targets: int = len(C.TARGETS), recipe=C.RECIPE, **size) -> keras.Model:
    """`size` overrides builder defaults, e.g. units=96 (hyperparameter search)."""
    r = _recipe(recipe)
    model = BUILDERS[name](lookback, n_past, horizon, n_future, n_targets, r, **size)
    opt = (keras.optimizers.AdamW(r["lr"], weight_decay=r["weight_decay"], clipnorm=1.0) if r["weight_decay"]
           else keras.optimizers.Adam(r["lr"], clipnorm=1.0))
    model.compile(optimizer=opt, loss=keras.losses.Huber(delta=1.0), metrics=["mae"])
    return model


def attention_model(model: keras.Model) -> keras.Model:
    """Sub-model returning (horizon x lookback) attention weights of a seq2seq_attn model."""
    layer = model.get_layer("attention")
    q, v = model.get_layer("decoder").output, model.get_layer("encoder").output[0]
    _, scores = layer([q, v], return_attention_scores=True)
    return keras.Model(model.inputs, scores)


def fit(model, train, val, y_mean, y_std, epochs=C.EPOCHS, recipe=C.RECIPE, verbose=2):
    """Train on per-pollutant standardised targets with early stopping and LR decay."""
    r = _recipe(recipe)
    ys = lambda w: (w.Y - y_mean) / y_std
    hist = model.fit(
        [train.Xp, train.Xf], ys(train), validation_data=([val.Xp, val.Xf], ys(val)),
        epochs=epochs, batch_size=r["batch"], verbose=verbose,
        callbacks=[keras.callbacks.EarlyStopping(patience=r["patience"], restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)])
    return {k: [float(v) for v in vals] for k, vals in hist.history.items()}


def predict(model, w, y_mean, y_std, batch=1024):
    out = model.predict([w.Xp, w.Xf], batch_size=batch, verbose=0) * y_std + y_mean
    return np.clip(out, 0, None)
