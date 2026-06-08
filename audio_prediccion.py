import os
import threading
from datetime import datetime
import tkinter as tk
from tkinter import messagebox

import numpy as np

# Audio I/O
import sounddevice as sd
from scipy.io.wavfile import write as wav_write

# ML + DSP
import tensorflow as tf
import librosa

# Plot embebido en Tkinter
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg


# =========================
# Configuración de grabación
# =========================
DURATION_SEC = 1.5
SAMPLE_RATE = 16000
CHANNELS = 1
OUT_DIR = "grabaciones"
EXTENSION = ".wav"

# =========================
# Configuración de preprocesado (DEBE coincidir con entrenamiento)
# =========================
SR = 16000
DURATION = 1.2
N_SAMPLES = int(SR * DURATION)

N_FFT = 1024
HOP = 256
N_MELS = 64
FMAX = 4000
FRAMES = 1 + max(0, (N_SAMPLES - N_FFT) // HOP)

VOWELS = ["a", "e", "i", "o", "u"]

# =========================
# Ruta del modelo entrenado
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# MODEL_PATH = os.path.join(BASE_DIR, "EXPORT_MODEL", "vowels_cnn_tf210_savedmodel")
MODEL_PATH = os.path.join(BASE_DIR, "EXPORT_MODEL", "vowels_cnn_tf210.keras")
# Si usas .h5, comenta arriba y usa:
# MODEL_PATH = os.path.join(BASE_DIR, "EXPORT_MODEL", "vowels_cnn_tf210.h5")


def load_fix_audio(path, sr=SR, n_samples=N_SAMPLES, top_db=25):
    y, _ = librosa.load(path, sr=sr, mono=True)
    y, _ = librosa.effects.trim(y, top_db=top_db)

    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:
        y = y / (peak + 1e-8)

    if len(y) < n_samples:
        y = np.pad(y, (0, n_samples - len(y)))
    else:
        y = y[:n_samples]

    return y.astype(np.float32)


def mel_spec_db_fixed(y):
    S = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, fmax=FMAX, power=2.0, center=False
    )
    S_db = librosa.power_to_db(S, ref=np.max).astype(np.float32)

    cur = S_db.shape[1]
    if cur < FRAMES:
        S_db = np.pad(S_db, ((0, 0), (0, FRAMES - cur)), mode="constant", constant_values=S_db.min())
    elif cur > FRAMES:
        S_db = S_db[:, :FRAMES]

    return S_db  # [N_MELS, FRAMES]


def build_input_tensor_from_wav(path):
    y = load_fix_audio(path)
    S_db = mel_spec_db_fixed(y)
    S = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-8)
    X = S[np.newaxis, :, :, np.newaxis].astype(np.float32)
    return X, S_db


class GrabadorVocalesApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Grabador + Clasificador de vocales (con espectrograma)")

        self.selected_vowel = tk.StringVar(value="")

        self.is_recording = False
        self.model = None

        os.makedirs(OUT_DIR, exist_ok=True)

        # --- UI (arriba) ---
        title = tk.Label(
            root,
            text="Selecciona (opcional) vocal real, graba y el modelo clasificará. Se mostrará el espectrograma.",
            font=("Arial", 12, "bold")
        )
        title.pack(pady=8)


        # Vocal real (opcional)
        frame_vowel = tk.LabelFrame(root, text="Vocal real (opcional, para evaluar)", padx=10, pady=10)
        frame_vowel.pack(padx=10, pady=6, fill="x")

        for v in VOWELS:
            tk.Radiobutton(frame_vowel, text=v.upper(), value=v,
                           variable=self.selected_vowel, indicatoron=False, width=8).pack(side="left", padx=5, pady=5)

        # Estado y botones
        self.status_label = tk.Label(root, text="Cargando modelo...", font=("Arial", 11))
        self.status_label.pack(pady=6)

        btns = tk.Frame(root)
        btns.pack(pady=4)

        self.record_btn = tk.Button(
            btns, text=f"GRABAR ({DURATION_SEC:.1f} s)",
            font=("Arial", 12, "bold"), command=self.on_record_click,
            width=20, height=2
        )
        self.record_btn.pack(side="left", padx=8)

        self.reset_btn = tk.Button(
            btns, text="OTRO INTENTO", font=("Arial", 11),
            command=self.on_reset, width=16, height=2, state="disabled"
        )
        self.reset_btn.pack(side="left", padx=8)

        self.last_file_label = tk.Label(root, text="", font=("Arial", 10))
        self.last_file_label.pack(pady=3)

        self.result_label = tk.Label(root, text="", font=("Arial", 14, "bold"))
        self.result_label.pack(pady=6)

        # --- Zona inferior: probs + espectrograma ---
        bottom = tk.Frame(root)
        bottom.pack(padx=10, pady=8, fill="both", expand=True)

        # Probabilidades
        left = tk.Frame(bottom)
        left.pack(side="left", fill="y", padx=(0, 10))

        self.probs_text = tk.Text(left, height=10, width=34)
        self.probs_text.pack()
        self.probs_text.config(state="disabled")

        # Espectrograma (matplotlib embebido)
        right = tk.Frame(bottom)
        right.pack(side="left", fill="both", expand=True)

        self.fig = Figure(figsize=(6.2, 3.4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.ax.set_title("Espectrograma Mel (dB)")
        self.ax.set_xlabel("Frames")
        self.ax.set_ylabel("Mel bins")

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas_widget = self.canvas.get_tk_widget()
        self.canvas_widget.pack(fill="both", expand=True)

        self._im = None  # para manejar el redraw del heatmap

        # Cargar modelo en background
        self.record_btn.config(state="disabled")
        th = threading.Thread(target=self.load_model_bg, daemon=True)
        th.start()

    # -------------------------
    # Modelo
    # -------------------------
    def load_model_bg(self):
        try:
            if not os.path.exists(MODEL_PATH):
                raise FileNotFoundError(
                    f"No se encontró el modelo en:\n{MODEL_PATH}\n\n"
                    "Asegúrate de copiar EXPORT_MODEL dentro de la carpeta del script."
                )
            model = tf.keras.models.load_model(MODEL_PATH)
            _ = model(np.zeros((1, N_MELS, FRAMES, 1), dtype=np.float32), training=False)
            self.model = model
            self.root.after(0, self.on_model_loaded_ok)
        except Exception as e:
            self.root.after(0, self.on_model_loaded_err, str(e))

    def on_model_loaded_ok(self):
        self.status_label.config(text="Modelo cargado. Listo para grabar.")
        self.record_btn.config(state="normal")

    def on_model_loaded_err(self, err: str):
        self.status_label.config(text="No se pudo cargar el modelo.")
        messagebox.showerror("Error modelo", err)

    # -------------------------
    # UI helpers
    # -------------------------
    def on_reset(self):
        self.is_recording = False
        self.status_label.config(text="Listo para grabar.")
        self.last_file_label.config(text="")
        self.result_label.config(text="")

        self.probs_text.config(state="normal")
        self.probs_text.delete("1.0", "end")
        self.probs_text.config(state="disabled")

        # limpiar espectrograma
        self.ax.clear()
        self.ax.set_title("Espectrograma Mel (dB)")
        self.ax.set_xlabel("Frames")
        self.ax.set_ylabel("Mel bins")
        self._im = None
        self.canvas.draw_idle()

        self.reset_btn.config(state="disabled")
        self.record_btn.config(state="normal")

    def on_record_click(self):
        if self.is_recording or self.model is None:
            return
        self.is_recording = True
        self.record_btn.config(state="disabled")
        self.reset_btn.config(state="disabled")
        self.status_label.config(text="Grabando...")

        th = threading.Thread(target=self.record_save_and_classify, daemon=True)
        th.start()

    # -------------------------
    # Grabación + clasificación
    # -------------------------
    def record_save_and_classify(self):
        try:
            frames = int(DURATION_SEC * SAMPLE_RATE)

            audio = sd.rec(frames, samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="float32")
            sd.wait()

            audio_int16 = np.clip(audio, -1.0, 1.0)
            audio_int16 = (audio_int16 * 32767).astype(np.int16)

            stamp = datetime.now().strftime("%d%m%Y%H%M%S")

            v_real = self.selected_vowel.get().strip()
            v_real = v_real if v_real in VOWELS else "x"

            filename = f"{v_real}_{stamp}{EXTENSION}"
            path = os.path.join(OUT_DIR, filename)
            wav_write(path, SAMPLE_RATE, audio_int16)

            X, S_db = build_input_tensor_from_wav(path)
            probs = self.model.predict(X, verbose=0)[0]
            pred_id = int(np.argmax(probs))
            pred_vowel = VOWELS[pred_id]

            self.root.after(0, self.on_done_ok, path, pred_vowel, probs, v_real, S_db)
        except Exception as e:
            self.root.after(0, self.on_done_err, str(e))

    def on_done_ok(self, path: str, pred_vowel: str, probs: np.ndarray, v_real: str, S_db: np.ndarray):
        self.status_label.config(text="Listo. Grabación clasificada.")
        self.last_file_label.config(text=f"Último archivo: {path}")

        if v_real in VOWELS:
            ok = "ACERTÓ" if pred_vowel == v_real else "NO COINCIDE"
            self.result_label.config(text=f"Predicción: {pred_vowel.upper()} | Real: {v_real.upper()} {ok}")
        else:
            self.result_label.config(text=f"Predicción: {pred_vowel.upper()}")

        # Probabilidades
        self.probs_text.config(state="normal")
        self.probs_text.delete("1.0", "end")
        self.probs_text.insert("end", "Probabilidades:\n\n")
        for v, p in zip(VOWELS, probs):
            self.probs_text.insert("end", f"  {v.upper()}: {p:.4f}\n")
        self.probs_text.config(state="disabled")

        # Espectrograma
        self.draw_spectrogram(S_db)

        self.is_recording = False
        self.reset_btn.config(state="normal")

    def draw_spectrogram(self, S_db: np.ndarray):
        # S_db: [N_MELS, FRAMES]
        self.ax.clear()
        self.ax.set_title("Espectrograma Mel (dB)")
        self.ax.set_xlabel("Frames")
        self.ax.set_ylabel("Mel bins")

        self._im = self.ax.imshow(
            S_db,
            origin="lower",
            aspect="auto",
            interpolation="nearest"
        )
        # Colorbar (crear solo una vez)
        # Si ya existe, la recreación por clear() la elimina, así que la creamos de nuevo cada vez.
        self.fig.colorbar(self._im, ax=self.ax, fraction=0.046, pad=0.04, label="dB")

        self.canvas.draw_idle()

    def on_done_err(self, err: str):
        self.status_label.config(text="Error.")
        self.is_recording = False
        self.record_btn.config(state="normal")
        messagebox.showerror("Error", f"Ocurrió un error:\n{err}")


if __name__ == "__main__":
    root = tk.Tk()
    app = GrabadorVocalesApp(root)
    root.mainloop()
