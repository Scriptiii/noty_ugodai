"""Интерактивный тренажёр нот для шестиструнной гитары.

Зависимости: pip install sounddevice numpy
Запуск:      python noty_ugodai.py

Звук считывается через sounddevice в аудиопотоке, а анализ высоты тона
выполняется в отдельном рабочем потоке. Tkinter остаётся отзывчивым.
"""

from __future__ import annotations

import math
import queue
import random
import sys
import threading
import time
import tkinter as tk
from collections import deque
from statistics import median
from tkinter import messagebox, ttk
from typing import Optional

_audio_import_errors: dict[str, ImportError | OSError] = {}

try:
    import numpy as np
except (ImportError, OSError) as error:
    np = None
    _audio_import_errors["numpy"] = error

try:
    import sounddevice as sd
except (ImportError, OSError) as error:
    sd = None
    _audio_import_errors["sounddevice"] = error


# Цвета интерфейса.
BG = "#111820"
PANEL = "#1B2732"
PANEL_LIGHT = "#243442"
TEXT = "#F2F6F8"
MUTED = "#A8B5BF"
ACCENT = "#57D6B1"
GREEN = "#1E8A68"
RED = "#B64C55"
GRAY = "#59636D"

# На стане используются диезы и буквенные названия в стандартном порядке.
# Пара: индекс буквы C–B и признак диеза.
STAFF_SPELLING = (
    (0, False), (0, True), (1, False), (1, True),
    (2, False), (3, False), (3, True), (4, False),
    (4, True), (5, False), (5, True), (6, False),
)
STAFF_LETTER_INDEX = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
# MIDI-номера открытых струн: шестая струна → первая, стандартный строй E–A–D–G–B–E.
OPEN_STRINGS = (40, 45, 50, 55, 59, 64)
NATURAL_NOTES = (0, 2, 4, 5, 7, 9, 11)
SHARP_NOTES = (1, 3, 6, 8, 10)


def staff_step_for_midi(midi_note: int) -> tuple[int, bool]:
    """Число диатонических шагов от E4 и наличие диеза для ноты на стане."""
    letter_index, sharp = STAFF_SPELLING[midi_note % 12]
    octave = midi_note // 12 - 1
    return (octave - 4) * 7 + (letter_index - STAFF_LETTER_INDEX["E"]), sharp


class PitchDetector:
    """Оценка основной частоты методом YIN на основе автокорреляции FFT."""

    FRAME_SIZE = 4096
    MIN_FREQUENCY = 60.0
    MAX_FREQUENCY = 1300.0
    YIN_THRESHOLD = 0.18

    @classmethod
    def detect(cls, frame, sample_rate: int, gain: float = 1.0) -> tuple[Optional[float], float, float]:
        """Возвращает частоту, уверенность и RMS после усиления."""
        if np is None or len(frame) < cls.FRAME_SIZE:
            return None, 0.0, 0.0

        signal = np.asarray(frame, dtype=np.float64)
        signal = signal - np.mean(signal)
        # YIN измеряет период независимо от громкости. Усилить достаточно RMS.
        rms = float(np.sqrt(np.mean(signal * signal))) * gain
        if rms < 0.001:
            return None, 0.0, rms

        size = len(signal)
        # Автокорреляция через FFT; из неё строим разностную функцию YIN.
        fft_size = 1 << (2 * size - 1).bit_length()
        spectrum = np.fft.rfft(signal, n=fft_size)
        autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)[:size]

        max_lag = min(int(sample_rate / cls.MIN_FREQUENCY), size // 2 - 1)
        min_lag = max(2, int(sample_rate / cls.MAX_FREQUENCY))
        lags = np.arange(1, max_lag + 1)
        energy_prefix = np.concatenate(([0.0], np.cumsum(signal * signal)))
        first_energy = energy_prefix[size - lags]
        shifted_energy = energy_prefix[size] - energy_prefix[lags]
        difference = first_energy + shifted_energy - 2.0 * autocorrelation[lags]
        difference = np.maximum(difference, 0.0)

        cumulative = np.cumsum(difference)
        cmndf = np.ones(max_lag + 1, dtype=np.float64)
        cmndf[1:] = difference * lags / np.maximum(cumulative, 1e-15)

        # Выбираем первый достаточно глубокий локальный минимум — это помогает
        # предпочесть основной тон его более коротким гармоническим периодам.
        chosen_lag = None
        for lag in range(min_lag, max_lag):
            if (
                cmndf[lag] < cls.YIN_THRESHOLD
                and cmndf[lag] <= cmndf[lag - 1]
                and cmndf[lag] <= cmndf[lag + 1]
            ):
                chosen_lag = lag
                while chosen_lag + 1 < max_lag and cmndf[chosen_lag + 1] < cmndf[chosen_lag]:
                    chosen_lag += 1
                break

        if chosen_lag is None:
            search = cmndf[min_lag:max_lag]
            if not len(search):
                return None, 0.0, rms
            chosen_lag = min_lag + int(np.argmin(search))
            if cmndf[chosen_lag] > 0.32:
                return None, 0.0, rms

        # Параболическая интерполяция между отсчётами повышает точность строя.
        left = cmndf[max(1, chosen_lag - 1)]
        center = cmndf[chosen_lag]
        right = cmndf[min(max_lag, chosen_lag + 1)]
        denominator = left - 2.0 * center + right
        adjustment = 0.0 if abs(denominator) < 1e-12 else 0.5 * (left - right) / denominator
        refined_lag = chosen_lag + max(-1.0, min(1.0, adjustment))
        frequency = sample_rate / refined_lag
        if not cls.MIN_FREQUENCY <= frequency <= cls.MAX_FREQUENCY:
            return None, 0.0, rms
        return float(frequency), float(1.0 - center), rms


class AudioDependencyError(RuntimeError):
    """Библиотеки аудио не загрузились при запуске программы."""


class AudioEngine:
    """Микрофонный поток и отдельный поток анализа аудиоблоков."""

    SAMPLE_RATE = 44100
    BLOCK_SIZE = 2048
    # Анализ ~14 раз/с вместо анализа каждого блока (~22 раз/с).
    HOP_SIZE = 3072

    def __init__(self):
        self.running = False
        self.latest_rms = 0.0
        self.input_gain = 1.0
        self.audio_queue: queue.Queue = queue.Queue(maxsize=8)
        self.result_queue: queue.Queue = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.stream = None
        self.worker = None
        self.callback_error = None

    def _audio_callback(self, indata, frames, timing, status):
        """Вызывается sounddevice; здесь нет обращений к Tkinter."""
        try:
            # Только копирование входных данных и неблокирующая передача.
            # RMS и FFT рассчитываются ниже, в отдельном рабочем потоке.
            block = indata[:, 0].copy()
            self.audio_queue.put_nowait(block)
        except queue.Full:
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self.audio_queue.put_nowait(block)
            except queue.Full:
                pass
        except Exception as error:
            self.callback_error = error

    @staticmethod
    def _put_latest(target_queue: queue.Queue, item) -> None:
        try:
            target_queue.put_nowait(item)
        except queue.Full:
            try:
                target_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                target_queue.put_nowait(item)
            except queue.Full:
                pass

    def _analysis_worker(self):
        buffered = np.empty(0, dtype=np.float32)
        while True:
            # Queue.get() sleeps while there is no audio; this worker never spins.
            block = self.audio_queue.get()
            if block is None or self.stop_event.is_set():
                break
            gain = self.input_gain
            self.latest_rms = float(np.sqrt(np.mean(block * block))) * gain
            buffered = np.concatenate((buffered, block))
            while len(buffered) >= PitchDetector.FRAME_SIZE:
                frame = buffered[: PitchDetector.FRAME_SIZE]
                buffered = buffered[self.HOP_SIZE :]
                frequency, confidence, rms = PitchDetector.detect(frame, self.SAMPLE_RATE, gain)
                self._put_latest(self.result_queue, (frequency, confidence, rms))

    def _stop_worker(self):
        """Опустошает очередь и будит ожидающий worker для быстрого завершения."""
        self.stop_event.set()
        try:
            while True:
                self.audio_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.audio_queue.put_nowait(None)
        except queue.Full:
            pass
        if self.worker is not None:
            self.worker.join(timeout=1.0)
            self.worker = None

    def start(self):
        if _audio_import_errors:
            details = "\n".join(f"{package}: {error}" for package, error in _audio_import_errors.items())
            if getattr(sys, "frozen", False):
                help_text = "Откройте рабочую сборку тренажёра или пересоберите EXE с зависимостями."
            else:
                help_text = (
                    "Проверьте библиотеки в Python, которым запущен тренажёр:\n"
                    f'"{sys.executable}" -m pip install numpy sounddevice'
                )
            raise AudioDependencyError(f"Не удалось загрузить библиотеки аудио.\n\n{details}\n\n{help_text}")
        if self.running:
            return

        self.stop_event.clear()
        self.callback_error = None
        self.latest_rms = 0.0
        self.audio_queue = queue.Queue(maxsize=8)
        self.result_queue = queue.Queue(maxsize=8)
        self.worker = threading.Thread(target=self._analysis_worker, name="pitch-analysis", daemon=True)
        self.worker.start()
        try:
            self.stream = sd.InputStream(
                samplerate=self.SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=self.BLOCK_SIZE,
                callback=self._audio_callback,
            )
            self.stream.start()
            self.running = True
        except Exception:
            if self.stream is not None:
                try:
                    self.stream.close()
                except Exception:
                    pass
                self.stream = None
            self._stop_worker()
            raise

    def stop(self):
        self.running = False
        if self.stream is not None:
            try:
                self.stream.stop()
            except Exception:
                pass
            try:
                self.stream.close()
            except Exception:
                pass
            self.stream = None
        self._stop_worker()
        self.latest_rms = 0.0


class GainKnob(tk.Frame):
    """Ручка программного усиления с управлением мышью и клавиатурой."""

    MIN_DB = -12
    MAX_DB = 24

    def __init__(self, parent, on_change):
        super().__init__(parent, bg=PANEL)
        self._on_change = on_change
        self._db = 0
        self._drag_start_y = 0
        self._drag_start_db = 0

        dial = tk.Canvas(self, width=56, height=56, bg=PANEL, cursor="sb_v_double_arrow",
                         takefocus=True, highlightthickness=1,
                         highlightbackground=PANEL, highlightcolor=ACCENT)
        dial.pack(side="left")
        dial.create_arc(4, 4, 52, 52, start=225, extent=-270, style="arc", outline="#52606D", width=3)
        self._arc = dial.create_arc(4, 4, 52, 52, start=225, style="arc", outline=ACCENT, width=3)
        dial.create_oval(9, 9, 47, 47, fill=PANEL_LIGHT, outline="")
        self._needle = dial.create_line(28, 28, 28, 14, fill=TEXT, width=3, capstyle="round")
        self._dial = dial

        labels = tk.Frame(self, bg=PANEL)
        labels.pack(side="left", padx=(6, 0))
        tk.Label(labels, text="GAIN", bg=PANEL, fg=MUTED, font=("Segoe UI", 9, "bold")).pack(anchor="w")
        self._value_label = tk.Label(labels, width=7, anchor="w", bg=PANEL, fg=ACCENT,
                                     font=("Consolas", 10, "bold"))
        self._value_label.pack(anchor="w")

        dial.bind("<Button-1>", self._start_drag)
        dial.bind("<B1-Motion>", self._drag)
        dial.bind("<Double-Button-1>", self._reset)
        dial.bind("<MouseWheel>", self._wheel)
        dial.bind("<Button-4>", lambda _event: self._step(1))
        dial.bind("<Button-5>", lambda _event: self._step(-1))
        for key, step in (("Up", 1), ("Right", 1), ("Down", -1), ("Left", -1)):
            dial.bind(f"<{key}>", lambda _event, step=step: self._step(step))
        dial.bind("<Home>", lambda _event: self._step(-self._db))
        self._draw()

    def _draw(self):
        sweep = 270 * (self._db - self.MIN_DB) / (self.MAX_DB - self.MIN_DB)
        angle = math.radians(225 - sweep)
        self._dial.itemconfigure(self._arc, extent=-sweep)
        self._dial.coords(self._needle, 28, 28, 28 + 14 * math.cos(angle), 28 - 14 * math.sin(angle))
        value = f"{self._db:+d}" if self._db else "0"
        self._value_label.configure(text=f"{value} дБ")

    def _set_db(self, value):
        value = max(self.MIN_DB, min(self.MAX_DB, value))
        if value != self._db:
            self._db = value
            self._on_change(10 ** (value / 20))
            self._draw()

    def _start_drag(self, event):
        self._dial.focus_set()
        self._drag_start_y = event.y_root
        self._drag_start_db = self._db

    def _drag(self, event):
        self._set_db(self._drag_start_db + round((self._drag_start_y - event.y_root) / 3))

    def _reset(self, event):
        self._set_db(0)
        self._start_drag(event)
        return "break"

    def _step(self, delta):
        self._set_db(self._db + delta)
        return "break"

    def _wheel(self, event):
        if event.delta:
            return self._step(1 if event.delta > 0 else -1)
        return "break"


class NoteTrainerApp:
    """Главное окно, настройки тренировки и игровая логика."""

    UI_UPDATE_MS = 75  # Около 13 обновлений интерфейса в секунду.

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Нотный тренажёр — гитара")
        self.root.geometry("820x900")
        self.root.minsize(740, 800)
        self.root.configure(bg=BG)
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        self.audio = AudioEngine()
        self.pitch_threshold = 0.012
        self.note_set_var = tk.StringVar(value="Смешанные")
        self.first_three_frets_var = tk.BooleanVar(value=False)
        self.threshold_var = tk.DoubleVar(value=self.pitch_threshold)

        self.target_midi = 64
        self.last_target: Optional[int] = None
        self.pending_advance = False
        self.advance_after_id = None
        self.input_armed = True
        self.active_midi: Optional[int] = None
        self.silence_since: Optional[float] = None
        self.feedback_generation = 0
        self.current_feedback = "neutral"
        self._meter_level = 0.0
        self.pitch_history = deque(maxlen=3)
        self.candidate_midi: Optional[int] = None
        self.candidate_count = 0
        self.candidate_since: Optional[float] = None

        self._configure_styles()
        self._build_ui()
        self._select_new_target()
        self._poll_audio()

    def _configure_styles(self):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("TFrame", background=BG)
        style.configure("Panel.TFrame", background=PANEL)
        style.configure("TLabel", background=BG, foreground=TEXT, font=("Segoe UI", 11))
        style.configure("Muted.TLabel", background=BG, foreground=MUTED, font=("Segoe UI", 10))
        style.configure("Panel.TLabel", background=PANEL, foreground=TEXT, font=("Segoe UI", 11))
        style.configure("PanelMuted.TLabel", background=PANEL, foreground=MUTED, font=("Segoe UI", 10))
        style.configure("TCombobox", fieldbackground=PANEL_LIGHT, background=PANEL_LIGHT, foreground=TEXT)
        style.map("TCombobox", fieldbackground=[("readonly", PANEL_LIGHT)], foreground=[("readonly", TEXT)])
        style.configure("TCheckbutton", background=PANEL, foreground=TEXT, font=("Segoe UI", 10))
        style.map("TCheckbutton", background=[("active", PANEL)], foreground=[("active", TEXT)])

    def _build_ui(self):
        outer = tk.Frame(self.root, bg=BG, padx=24, pady=18)
        outer.pack(fill="both", expand=True)

        header = tk.Frame(outer, bg=BG)
        header.pack(fill="x", pady=(0, 14))
        tk.Label(header, text="НОТНЫЙ ТРЕНАЖЁР", bg=BG, fg=ACCENT,
                 font=("Segoe UI", 11, "bold")).pack(anchor="w")
        tk.Label(header, text="Шестиструнная гитара", bg=BG, fg=TEXT,
                 font=("Segoe UI", 23, "bold")).pack(anchor="w", pady=(3, 0))

        target_card = tk.Frame(outer, bg=PANEL, padx=18, pady=12)
        target_card.pack(fill="x", pady=(0, 12))
        tk.Label(target_card, text="СЫГРАЙТЕ ЭТУ НОТУ", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 10, "bold")).pack(pady=(0, 0))
        self.staff_canvas = tk.Canvas(target_card, height=180, bg="#F8FAFC", highlightthickness=0)
        self.staff_canvas.pack(fill="x", pady=(8, 5))
        self.staff_canvas.bind("<Configure>", lambda _event: self._draw_target_staff())
        self.mode_hint = tk.Label(target_card, text="Цифра 8 под ключом: гитара звучит на октаву ниже записи", bg=PANEL, fg=MUTED,
                                  font=("Segoe UI", 10))
        self.mode_hint.pack()

        self.status_frame = tk.Frame(outer, bg=GRAY, padx=12, pady=10)
        self.status_frame.pack(fill="x", pady=(0, 12))
        self.status_label = tk.Label(self.status_frame, text="Ожидание ноты", bg=GRAY, fg="white",
                                     font=("Segoe UI", 12, "bold"))
        self.status_label.pack()

        settings = tk.Frame(outer, bg=PANEL, padx=16, pady=12)
        settings.pack(fill="x", pady=(0, 12))
        tk.Label(settings, text="НАСТРОЙКИ ТРЕНИРОВКИ", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 9))
        tk.Label(settings, text="Набор нот", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 10)).grid(row=1, column=0, sticky="w", padx=(0, 10))
        self.note_set_combo = ttk.Combobox(
            settings, textvariable=self.note_set_var, state="readonly", width=18,
            values=("Чистые", "С диезами (#)", "Смешанные"),
        )
        self.note_set_combo.grid(row=1, column=1, sticky="w", padx=(0, 22))
        self.note_set_combo.bind("<<ComboboxSelected>>", self._settings_changed)
        self.first_three_frets_check = ttk.Checkbutton(
            settings,
            text="Тренировка на первых 3 ладах",
            variable=self.first_three_frets_var,
            command=self._settings_changed,
        )
        self.first_three_frets_check.grid(row=1, column=2, sticky="w")

        threshold_row = tk.Frame(settings, bg=PANEL)
        threshold_row.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        settings.grid_columnconfigure(2, weight=1)
        tk.Label(threshold_row, text="Порог шума", bg=PANEL, fg=TEXT,
                 font=("Segoe UI", 10)).pack(side="left")
        tk.Label(threshold_row, text="Подстройте, если шум срабатывает или тихая нота не ловится",
                 bg=PANEL, fg=MUTED, font=("Segoe UI", 9)).pack(side="left", padx=(10, 0))
        self.threshold_value = tk.Label(threshold_row, text="0.012", bg=PANEL, fg=ACCENT,
                                        font=("Consolas", 10, "bold"))
        self.threshold_value.pack(side="right")
        self.threshold_scale = tk.Scale(
            settings, from_=0.002, to=0.060, resolution=0.001, orient="horizontal",
            variable=self.threshold_var, command=self._threshold_changed,
            bg=PANEL, fg=TEXT, troughcolor=PANEL_LIGHT, activebackground=ACCENT,
            highlightthickness=0, showvalue=False, bd=0, sliderlength=18,
        )
        self.threshold_scale.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(0, 0))

        meter_panel = tk.Frame(outer, bg=PANEL, padx=16, pady=11)
        meter_panel.pack(fill="x", pady=(0, 12))
        GainKnob(meter_panel, self._gain_changed).pack(side="right", padx=(14, 0))
        meter_body = tk.Frame(meter_panel, bg=PANEL)
        meter_body.pack(side="left", fill="x", expand=True)
        meter_head = tk.Frame(meter_body, bg=PANEL)
        meter_head.pack(fill="x")
        tk.Label(meter_head, text="УРОВЕНЬ МИКРОФОНА", bg=PANEL, fg=MUTED,
                 font=("Segoe UI", 9, "bold")).pack(side="left")
        self.meter_text = tk.Label(meter_head, text="Сигнал: 0.000  ·  Порог: 0.012",
                                   bg=PANEL, fg=TEXT, font=("Consolas", 9))
        self.meter_text.pack(side="right")
        self.meter_canvas = tk.Canvas(meter_body, height=24, bg=PANEL, highlightthickness=0)
        self.meter_canvas.pack(fill="x", pady=(7, 0))
        self.meter_background = self.meter_canvas.create_rectangle(0, 2, 1, 22, fill="#34434F", outline="")
        self.meter_fill = self.meter_canvas.create_rectangle(0, 2, 0, 22, fill="#55AFA0", outline="")
        self.meter_threshold = self.meter_canvas.create_line(0, 0, 0, 24, fill="#FFFFFF", width=2)
        self.meter_canvas.bind("<Configure>", lambda _event: self._draw_meter())

        controls = tk.Frame(outer, bg=BG)
        controls.pack(fill="x", pady=(0, 7))
        self.listen_button = tk.Button(
            controls, text="▶  Начать прослушивание", command=self._toggle_listening,
            bg=ACCENT, fg="#10201B", activebackground="#78E2C2", activeforeground="#10201B",
            relief="flat", bd=0, padx=18, pady=11, cursor="hand2",
            font=("Segoe UI", 11, "bold"),
        )
        self.listen_button.pack(side="left")
        self.listen_state = tk.Label(controls, text="Микрофон выключен", bg=BG, fg=MUTED,
                                     font=("Segoe UI", 10))
        self.listen_state.pack(side="left", padx=(13, 0))

        tk.Label(outer,
                 text="Стандартный строй: E–A–D–G–B–E  ·  Анализ основной частоты с защитой от гармоник",
                 bg=BG, fg=MUTED, font=("Segoe UI", 9)).pack(anchor="w", pady=(4, 0))

    def _available_notes(self) -> tuple[int, ...]:
        selected = self.note_set_var.get()
        if selected == "Чистые":
            return NATURAL_NOTES
        if selected == "С диезами (#)":
            return SHARP_NOTES
        return tuple(range(12))

    def _target_midi_candidates(self) -> list[int]:
        """Ноты с конкретной октавой в рабочем диапазоне гитары."""
        pitch_classes = set(self._available_notes())
        if self.first_three_frets_var.get():
            return sorted({
                open_midi + fret
                for open_midi in OPEN_STRINGS
                for fret in range(4)
                if (open_midi + fret) % 12 in pitch_classes
            })
        # Диапазон открытой шестой струны E2 — E5 на верхнем регистре.
        return [midi_note for midi_note in range(40, 77) if midi_note % 12 in pitch_classes]

    def _draw_target_staff(self):
        """Рисует конкретную высоту на стане скрипичного ключа без буквенной подписи."""
        if not hasattr(self, "staff_canvas"):
            return
        canvas = self.staff_canvas
        canvas.delete("all")
        width = max(canvas.winfo_width(), 600)
        ink = "#111820"
        # Гитарная партитура записывается на октаву выше звучания.
        staff_top = 70
        staff_bottom = 118
        line_spacing = 12
        pixels_per_step = line_spacing // 2
        staff_left = 112
        staff_right = width - 34

        # Линии стана: снизу вверх E4, G4, B4, D5, F5.
        for line_index in range(5):
            y = staff_top + line_index * line_spacing
            canvas.create_line(staff_left, y, staff_right, y, fill=ink, width=1)

        # Скрипичный ключ; знак входит в шрифты музыкальных символов Windows.
        canvas.create_text(
            67, (staff_top + staff_bottom) / 2,
            text="\U0001D11E", fill=ink, font=("Segoe UI Symbol", 64),
        )
        canvas.create_text(67, 145, text="8", fill=ink, font=("Segoe UI", 11, "bold"))

        staff_step, is_sharp = staff_step_for_midi(self.target_midi + 12)
        note_y = staff_bottom - staff_step * pixels_per_step
        note_x = width // 2

        # Добавляем все нужные добавочные линейки ниже/выше стана.
        if staff_step < 0:
            ledger_steps = range(-2, staff_step - 1, -2)
        else:
            ledger_steps = range(10, staff_step + 1, 2)
        for ledger_step in ledger_steps:
            ledger_y = staff_bottom - ledger_step * pixels_per_step
            canvas.create_line(note_x - 17, ledger_y, note_x + 17, ledger_y, fill=ink, width=1)

        if is_sharp:
            sharp_x = note_x - 28
            canvas.create_line(sharp_x - 4, note_y - 13, sharp_x - 1, note_y + 12, fill=ink, width=2)
            canvas.create_line(sharp_x + 4, note_y - 15, sharp_x + 7, note_y + 10, fill=ink, width=2)
            canvas.create_line(sharp_x - 10, note_y - 4, sharp_x + 10, note_y - 7, fill=ink, width=2)
            canvas.create_line(sharp_x - 9, note_y + 5, sharp_x + 11, note_y + 2, fill=ink, width=2)

        canvas.create_oval(note_x - 10, note_y - 7, note_x + 10, note_y + 7,
                           fill=ink, outline=ink)
        if staff_step <= 4:
            canvas.create_line(note_x + 9, note_y, note_x + 9, note_y - 42, fill=ink, width=2)
        else:
            canvas.create_line(note_x - 9, note_y, note_x - 9, note_y + 42, fill=ink, width=2)

    def _settings_changed(self, _event=None):
        if self.advance_after_id is not None:
            try:
                self.root.after_cancel(self.advance_after_id)
            except tk.TclError:
                pass
            self.advance_after_id = None
        self._select_new_target()

    def _select_new_target(self):
        self.advance_after_id = None
        available = self._target_midi_candidates()
        if len(available) > 1 and self.last_target in available:
            alternatives = [note for note in available if note != self.last_target]
        else:
            alternatives = available
        self.target_midi = random.choice(alternatives)
        self.last_target = self.target_midi
        self.pending_advance = False
        self._draw_target_staff()
        if self.first_three_frets_var.get():
            self.mode_hint.configure(text="Ноты доступны на открытых струнах и ладах 1–3 · 8 означает октавную запись гитары")
        else:
            self.mode_hint.configure(text="Цифра 8 под ключом: гитара звучит на октаву ниже записи")
        self._set_feedback("neutral", "Ожидание ноты")

    def _threshold_changed(self, value):
        self.pitch_threshold = float(value)
        self.threshold_value.configure(text=f"{self.pitch_threshold:.3f}")
        self._draw_meter()

    def _gain_changed(self, gain: float):
        self.audio.input_gain = gain

    def _toggle_listening(self):
        if self.audio.running:
            self.audio.stop()
            self.listen_button.configure(text="▶  Начать прослушивание", bg=ACCENT,
                                         activebackground="#78E2C2")
            self.listen_state.configure(text="Микрофон выключен", fg=MUTED)
            self._set_feedback("neutral", "Прослушивание остановлено")
            self._draw_meter()
            return

        try:
            self.audio.start()
        except AudioDependencyError as error:
            messagebox.showerror("Библиотеки аудио недоступны", str(error), parent=self.root)
            return
        except Exception as error:
            messagebox.showerror(
                "Не удалось включить микрофон",
                f"{error}\n\nПроверьте подключение и разрешение на доступ к микрофону.",
                parent=self.root,
            )
            return

        self.input_armed = True
        self.active_midi = None
        self.silence_since = None
        self.pitch_history.clear()
        self.candidate_midi = None
        self.candidate_count = 0
        self.candidate_since = None
        self.listen_button.configure(text="■  Остановить прослушивание", bg="#E58C8C",
                                     activebackground="#F0AAAA")
        self.listen_state.configure(text="Микрофон слушает", fg=ACCENT)
        self._set_feedback("neutral", "Слушаю — сыграйте целевую ноту")

    def _poll_audio(self):
        """Один ограниченный по частоте цикл для аудио-результатов и GUI."""
        if self.audio.running:
            results = []
            while True:
                try:
                    results.append(self.audio.result_queue.get_nowait())
                except queue.Empty:
                    break
            now = time.monotonic()
            current_rms = self.audio.latest_rms
            if current_rms < self.pitch_threshold * 0.75:
                if self.silence_since is None:
                    self.silence_since = now
                elif now - self.silence_since >= 0.12:
                    self.input_armed = True
                    self.active_midi = None
                    self.pitch_history.clear()
                    self.candidate_midi = None
                    self.candidate_count = 0
                    self.candidate_since = None
            else:
                self.silence_since = None

            for frequency, confidence, frame_rms in results:
                if frame_rms < self.pitch_threshold or frequency is None or confidence < 0.55:
                    # Громкий, но нестабильный блок сбрасывает подтверждение ноты.
                    if frame_rms >= self.pitch_threshold:
                        self.pitch_history.clear()
                        self.candidate_midi = None
                        self.candidate_count = 0
                        self.candidate_since = None
                    continue

                midi_float = 69.0 + 12.0 * math.log2(frequency / 440.0)
                self.pitch_history.append(midi_float)
                smoothed_midi = median(self.pitch_history)
                nearest_midi = int(round(smoothed_midi))

                # Требуем две последовательные оценки одной ноты. Медиана трёх
                # оценок убирает одиночные скачки частоты около границы нот.
                if nearest_midi == self.candidate_midi:
                    self.candidate_count += 1
                else:
                    self.candidate_midi = nearest_midi
                    self.candidate_count = 1
                    self.candidate_since = time.monotonic()

                stable_long_enough = (
                    self.candidate_since is not None
                    and time.monotonic() - self.candidate_since >= 0.06
                )
                may_process = self.input_armed or nearest_midi != self.active_midi
                if (
                    self.candidate_count >= 2
                    and stable_long_enough
                    and may_process
                ):
                    self.input_armed = False
                    self.active_midi = nearest_midi
                    self._process_note(nearest_midi, smoothed_midi)

            if self.audio.callback_error:
                error = self.audio.callback_error
                self.audio.stop()
                self.listen_button.configure(text="▶  Начать прослушивание", bg=ACCENT,
                                             activebackground="#78E2C2")
                self.listen_state.configure(text="Микрофон выключен", fg=MUTED)
                messagebox.showerror("Ошибка микрофона", str(error), parent=self.root)

        self._update_meter()
        self.root.after(self.UI_UPDATE_MS, self._poll_audio)

    def _process_note(self, midi_note: int, midi_float: float):
        if self.pending_advance:
            return
        # Небольшой допуск компенсирует погрешность оценки частоты и расстройку.
        if abs(midi_float - self.target_midi) <= 0.55:
            self.pending_advance = True
            self._set_feedback("correct", "Верно!")
            self.advance_after_id = self.root.after(500, self._select_new_target)
        else:
            self._set_feedback("incorrect", "Высота не совпала. Сыграйте ноту со стана.")

    def _set_feedback(self, kind: str, text: str, reset_after: Optional[int] = None):
        colors = {"neutral": GRAY, "correct": GREEN, "incorrect": RED}
        color = colors[kind]
        self.current_feedback = kind
        self.feedback_generation += 1
        generation = self.feedback_generation
        self.status_frame.configure(bg=color)
        self.status_label.configure(text=text, bg=color)
        if reset_after is not None:
            self.root.after(reset_after, lambda: self._reset_feedback(generation))

    def _reset_feedback(self, generation: int):
        if generation == self.feedback_generation and not self.pending_advance:
            self._set_feedback("neutral", "Ожидание следующей ноты")

    def _update_meter(self):
        rms = self.audio.latest_rms if self.audio.running else 0.0
        # Плавная шкала без лишнего движения; распознавание использует исходный RMS.
        self._meter_level = 0.55 * self._meter_level + 0.45 * rms if self.audio.running else 0.0
        self.meter_text.configure(text=f"Сигнал: {self._meter_level:.3f}  ·  Порог: {self.pitch_threshold:.3f}")
        self._draw_meter()

    def _draw_meter(self):
        if not hasattr(self, "meter_canvas"):
            return
        canvas = self.meter_canvas
        width = max(canvas.winfo_width(), 200)
        height = max(canvas.winfo_height(), 20)
        canvas.coords(self.meter_background, 0, 2, width, height - 2)
        maximum = 0.12
        level_x = min(width, int(width * max(0.0, self._meter_level) / maximum))
        fill = ACCENT if self._meter_level >= self.pitch_threshold else "#55AFA0"
        canvas.coords(self.meter_fill, 0, 2, level_x, height - 2)
        canvas.itemconfigure(self.meter_fill, fill=fill)
        threshold_x = min(width - 1, int(width * self.pitch_threshold / maximum))
        canvas.coords(self.meter_threshold, threshold_x, 0, threshold_x, height)

    def close(self):
        self.audio.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    NoteTrainerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
