
import os
import re
import random

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import librosa
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 0.  REPRODUCIBILIDAD
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

print("TF:", tf.__version__)

# 1.  DATASET
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "DATASET_OF_VOWELS")
assert os.path.isdir(DATASET_DIR), f"No existe: {DATASET_DIR}"

VOWELS      = ["a", "e", "i", "o", "u"]
label_to_id = {v: i for i, v in enumerate(VOWELS)}


def _parse_label(path: str):
    """Extrae la vocal del nombre de archivo (formato hX_ / mX_)."""
    m = re.match(r"^([hm])([aeiou])_", os.path.basename(path).lower())
    return m.group(2) if m else None


wav_paths = [
    os.path.join(root, f)
    for root, _, files in os.walk(DATASET_DIR)
    for f in files if f.lower().endswith(".wav")
]

df = pd.DataFrame(
    [(p, _parse_label(p)) for p in wav_paths if _parse_label(p)],
    columns=["path", "vowel"]
)

print(f"Audios válidos: {len(df)}")
print(df["vowel"].value_counts().reindex(VOWELS, fill_value=0))


# 2.  PARTE FRONTAL ACÚSTICA  (Acoustic Front-end)
# ── Hiperparámetros de la parte frontal ──────────────────────────────────────
SR        = 16_000                    # frecuencia de muestreo (Hz)
DURATION  = 1.2                       # duración objetivo por muestra (s)
N_SAMPLES = int(SR * DURATION)        # muestras por clip

N_FFT  = 1024   # tamaño de ventana DFT (Transformada Discreta de Fourier)
HOP    = 256    # desplazamiento entre ventanas (frame shift)
N_MELS = 64     # número de filtros triangulares Mel
FMAX   = 4000   # frecuencia máxima del banco (suficiente para voz)

# Número de frames con center=False → valor determinista
FRAMES = 1 + max(0, (N_SAMPLES - N_FFT) // HOP)
print(f"Dimensión del vector de características: ({N_MELS}, {FRAMES}, 1)")


def acoustic_frontend(path: str) -> np.ndarray:
    """
    Parte Frontal Acústica: señal WAV → vector de características Mel.

    Returns
    -------
    np.ndarray  shape (N_MELS, FRAMES, 1)  dtype float32
    """
    # 1. Carga y recorte de silencios
    y, _ = librosa.load(path, sr=SR, mono=True)
    y, _ = librosa.effects.trim(y, top_db=25)

    # 2. Normalización de amplitud
    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:
        y = y / (peak + 1e-8)

    # 3. Longitud fija
    if len(y) < N_SAMPLES:
        y = np.pad(y, (0, N_SAMPLES - len(y)))
    else:
        y = y[:N_SAMPLES]

    # 4. Banco de filtros Mel + conversión a dB
    S = librosa.feature.melspectrogram(
        y=y.astype(np.float32), sr=SR,
        n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, fmax=FMAX,
        power=2.0, center=False
    )
    S_db = librosa.power_to_db(S, ref=np.max).astype(np.float32)

    # Garantizar FRAMES fijos
    cur = S_db.shape[1]
    if cur < FRAMES:
        S_db = np.pad(S_db, ((0, 0), (0, FRAMES - cur)),
                      mode="constant", constant_values=S_db.min())
    else:
        S_db = S_db[:, :FRAMES]

    # 5. Normalización 0-1 por muestra
    lo, hi = S_db.min(), S_db.max()
    S_norm = (S_db - lo) / (hi - lo + 1e-8)

    return S_norm[:, :, np.newaxis]   # (N_MELS, FRAMES, 1)


# ── Construcción del dataset tensorial X, Y ───────────────────────────────────
paths = df["path"].values
y_ids = df["vowel"].map(label_to_id).values.astype(np.int32)

print("Extrayendo características...")
X = np.stack([acoustic_frontend(p) for p in paths]).astype(np.float32)
Y = tf.one_hot(y_ids, depth=len(VOWELS)).numpy()
print(f"Dataset listo: X={X.shape}  Y={Y.shape}")

# ── Split estratificado 70 / 15 / 15 ─────────────────────────────────────────
def _stratified_split(y, train=0.70, val=0.15, seed=SEED):
    rng = np.random.default_rng(seed)
    idx_tr, idx_val, idx_te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n    = len(idx)
        n_tr = int(round(train * n))
        n_v  = int(round(val * n))
        idx_tr.extend(idx[:n_tr])
        idx_val.extend(idx[n_tr:n_tr + n_v])
        idx_te.extend(idx[n_tr + n_v:])
    for lst in (idx_tr, idx_val, idx_te):
        rng.shuffle(lst)
    return np.array(idx_tr), np.array(idx_val), np.array(idx_te)


tr_idx, val_idx, te_idx = _stratified_split(y_ids)
X_tr,  X_val,  X_te  = X[tr_idx],  X[val_idx],  X[te_idx]
Y_tr,  Y_val,  Y_te  = Y[tr_idx],  Y[val_idx],  Y[te_idx]
print(f"Splits — train: {len(tr_idx)}  val: {len(val_idx)}  test: {len(te_idx)}")


# 3.  MODELO ACÚSTICO  (Acoustic Model)
def build_acoustic_model(input_shape: tuple, n_classes: int) -> keras.Model:
    """
    CNN 2D que modela P(vocal | espectrograma Mel).

    Bloque 1-3: Conv2D + BatchNorm + MaxPool   → extracción de patrones
    GlobalAveragePooling2D                      → compresión espacio-temporal
    Dense + Dropout                             → clasificación
    Softmax                                     → distribución de probabilidad
    """
    return keras.Sequential([
        layers.Input(shape=input_shape),

        # Bloque 1 — patrones locales
        layers.Conv2D(16, (3, 3), padding="same", activation="gelu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloque 2 — patrones intermedios
        layers.Conv2D(32, (3, 3), padding="same", activation="gelu"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Bloque 3 — representación abstracta
        layers.Conv2D(64, (3, 3), padding="same", activation="gelu"),
        layers.BatchNormalization(),
        layers.GlobalAveragePooling2D(),

        # Clasificador
        layers.Dropout(0.35),
        layers.Dense(64, activation="gelu"),
        layers.Dropout(0.25),
        layers.Dense(n_classes, activation="softmax"),  # P(vocal | O)

    ], name="acoustic_model")


model = build_acoustic_model(input_shape=(N_MELS, FRAMES, 1),
                              n_classes=len(VOWELS))
model.compile(
    optimizer=keras.optimizers.Adam(1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
model.summary()

# ── Entrenamiento ─────────────────────────────────────────────────────────────
callbacks = [
    keras.callbacks.EarlyStopping(
        monitor="val_accuracy", patience=10, restore_best_weights=True),
    keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=5, min_lr=1e-6),
]

history = model.fit(
    X_tr, Y_tr,
    validation_data=(X_val, Y_val),
    epochs=60,
    batch_size=32,
    callbacks=callbacks,
    verbose=1
)

# ── Curvas de aprendizaje ─────────────────────────────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(history.history["accuracy"],     label="train")
ax1.plot(history.history["val_accuracy"], label="val")
ax1.set_title("Accuracy"); ax1.legend(); ax1.grid(alpha=0.3)
ax2.plot(history.history["loss"],     label="train")
ax2.plot(history.history["val_loss"], label="val")
ax2.set_title("Loss"); ax2.legend(); ax2.grid(alpha=0.3)
plt.suptitle("Curvas de entrenamiento — Modelo Acústico")
plt.tight_layout(); plt.show()


# 4.  DECODIFICADOR  (Decoder)
def decode(probs: np.ndarray) -> str:
    """
    Greedy decoder.
    Selecciona la clase con mayor probabilidad posterior P(vocal | O).
    Equivalente al algoritmo de Viterbi sobre un vocabulario de 5 clases.
    """
    return VOWELS[int(np.argmax(probs))]


# ── Evaluación en conjunto de prueba ─────────────────────────────────────────
test_loss, test_acc = model.evaluate(X_te, Y_te, verbose=0)
print(f"\nTEST — loss: {test_loss:.4f}  |  accuracy: {test_acc:.4f}")

probs_te = model.predict(X_te, verbose=0)
y_pred_labels = np.array([decode(p) for p in probs_te])
y_true_labels = np.array([VOWELS[i] for i in np.argmax(Y_te, axis=1)])

# Matriz de confusión
cm = tf.math.confusion_matrix(
    np.array([label_to_id[v] for v in y_true_labels]),
    np.array([label_to_id[v] for v in y_pred_labels]),
    num_classes=len(VOWELS)
).numpy()

plt.figure(figsize=(5, 4))
plt.imshow(cm, interpolation="nearest")
plt.title("Matriz de confusión — conjunto test")
plt.xticks(range(len(VOWELS)), [v.upper() for v in VOWELS])
plt.yticks(range(len(VOWELS)), [v.upper() for v in VOWELS])
plt.xlabel("Predicción"); plt.ylabel("Real")
plt.colorbar(); plt.tight_layout(); plt.show()
print("Matriz de confusión:\n", cm)


# 5.  EXPORTAR MODELO  →  compatible con audio_prediccion.py
EXPORT_DIR = os.path.join(BASE_DIR, "EXPORT_MODEL")
os.makedirs(EXPORT_DIR, exist_ok=True)

keras_path = os.path.join(EXPORT_DIR, "vowels_cnn_tf210.keras")
h5_path    = os.path.join(EXPORT_DIR, "vowels_cnn_tf210.h5")
w_path     = os.path.join(EXPORT_DIR, "vowels_cnn.weights.h5")

model.save(keras_path)
model.save(h5_path)
model.save_weights(w_path)

print(f"\nModelo (.keras) : {keras_path}")
print(f"Modelo (.h5)    : {h5_path}")
print(f"Pesos           : {w_path}")
print("\nListo para usar con audio_prediccion.py")
