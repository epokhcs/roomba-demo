"""Programmatic sound effects for the Roomba simulator."""
from __future__ import annotations

import numpy as np
import pygame

SAMPLE_RATE = 22050


def _make_sine_burst(
    freq: float,
    duration_s: float,
    volume: float = 0.3,
    fade_out_ratio: float = 0.5,
) -> tuple[pygame.mixer.Sound, np.ndarray]:
    """Generate a short sine-wave burst with fade-out envelope.

    Returns (Sound, stereo_int16_array).
    """
    n = int(SAMPLE_RATE * duration_s)
    t = np.linspace(0, duration_s, n, dtype=np.float32)
    wave = np.sin(2 * np.pi * freq * t)

    # Fade-out envelope
    fade_start = int(n * (1.0 - fade_out_ratio))
    envelope = np.ones(n, dtype=np.float32)
    fade_len = n - fade_start
    if fade_len > 0:
        envelope[fade_start:] = np.linspace(1.0, 0.0, fade_len) ** 2

    wave *= envelope * volume
    samples = (wave * 32767).astype(np.int16)
    stereo = np.column_stack((samples, samples))
    return pygame.sndarray.make_sound(stereo), stereo


def _make_chord(
    freqs: list[float],
    duration_s: float,
    volume: float = 0.2,
) -> tuple[pygame.mixer.Sound, np.ndarray]:
    """Additive synthesis: sum of sine tones with shared fade-out.

    Returns (Sound, stereo_int16_array).
    """
    n = int(SAMPLE_RATE * duration_s)
    t = np.linspace(0, duration_s, n, dtype=np.float32)
    wave = np.zeros(n, dtype=np.float32)
    for f in freqs:
        wave += np.sin(2 * np.pi * f * t)
    wave /= len(freqs)

    envelope = np.linspace(1.0, 0.0, n, dtype=np.float32) ** 1.5
    wave *= envelope * volume

    samples = (wave * 32767).astype(np.int16)
    stereo = np.column_stack((samples, samples))
    return pygame.sndarray.make_sound(stereo), stereo


def _make_sweep(
    freq_start: float,
    freq_end: float,
    duration_s: float,
    volume: float = 0.25,
) -> tuple[pygame.mixer.Sound, np.ndarray]:
    """Frequency sweep from freq_start to freq_end.

    Returns (Sound, stereo_int16_array).
    """
    n = int(SAMPLE_RATE * duration_s)
    freq = np.linspace(freq_start, freq_end, n, dtype=np.float32)
    phase = 2 * np.pi * np.cumsum(freq) / SAMPLE_RATE
    wave = np.sin(phase).astype(np.float32)

    envelope = np.ones(n, dtype=np.float32)
    fade_len = n // 4
    if fade_len > 0:
        envelope[-fade_len:] = np.linspace(1.0, 0.0, fade_len) ** 2
    wave *= envelope * volume

    samples = (wave * 32767).astype(np.int16)
    stereo = np.column_stack((samples, samples))
    return pygame.sndarray.make_sound(stereo), stereo


class SoundEngine:
    """Synthesizes and plays short sound effects for the Roomba simulation.

    All sounds are generated at init time from numpy arrays.
    Cooldown logic prevents audio spam at high speed multipliers.
    """

    _COOLDOWNS_MS: dict[str, int] = {
        "bump": 200,
        "dirt": 100,
        "stuck": 1000,
        "complete": 0,
        "speed_up": 300,
        "speed_down": 300,
    }

    def __init__(self) -> None:
        self._available = True
        self._muted = False
        self._last_play: dict[str, int] = {}
        self._samples: dict[str, np.ndarray] = {}

        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(
                    frequency=SAMPLE_RATE, size=-16, channels=2, buffer=512
                )
        except pygame.error:
            self._available = False
            return

        bump_snd, bump_arr = self._synth_bump()
        dirt_snd, dirt_arr = _make_sine_burst(freq=880, duration_s=0.05, volume=0.20)
        stuck_snd, stuck_arr = _make_sine_burst(
            freq=90, duration_s=0.20, volume=0.15, fade_out_ratio=0.3
        )
        complete_snd, complete_arr = _make_chord(
            freqs=[523.25, 659.25, 783.99], duration_s=0.6, volume=0.25
        )
        speed_up_snd, speed_up_arr = _make_sweep(
            freq_start=400, freq_end=800, duration_s=0.08, volume=0.12
        )
        speed_down_snd, speed_down_arr = _make_sweep(
            freq_start=800, freq_end=400, duration_s=0.08, volume=0.12
        )

        self._sounds: dict[str, pygame.mixer.Sound] = {
            "bump": bump_snd,
            "dirt": dirt_snd,
            "stuck": stuck_snd,
            "complete": complete_snd,
            "speed_up": speed_up_snd,
            "speed_down": speed_down_snd,
        }
        self._samples = {
            "bump": bump_arr,
            "dirt": dirt_arr,
            "stuck": stuck_arr,
            "complete": complete_arr,
            "speed_up": speed_up_arr,
            "speed_down": speed_down_arr,
        }

    @staticmethod
    def _synth_bump() -> tuple[pygame.mixer.Sound, np.ndarray]:
        """Collision sound: layered low sine + filtered noise thud."""
        n = int(SAMPLE_RATE * 0.10)
        t = np.linspace(0, 0.10, n, dtype=np.float32)

        sine = np.sin(2 * np.pi * 120 * t)

        rng = np.random.default_rng(7)
        noise = rng.uniform(-1, 1, n).astype(np.float32)
        kernel = np.ones(12, dtype=np.float32) / 12
        noise = np.convolve(noise, kernel, mode="same")

        wave = 0.6 * sine + 0.4 * noise
        envelope = np.exp(-t * 40)
        wave *= envelope * 0.30

        samples = (wave * 32767).astype(np.int16)
        stereo = np.column_stack((samples, samples))
        return pygame.sndarray.make_sound(stereo), stereo

    @property
    def muted(self) -> bool:
        return self._muted

    def toggle_mute(self) -> None:
        self._muted = not self._muted

    def get_samples(self) -> dict[str, np.ndarray]:
        """Return raw int16 stereo arrays for all sounds (for video recording)."""
        return dict(self._samples)

    def play(self, name: str) -> None:
        """Play a named sound, respecting mute state and cooldown."""
        if not self._available or self._muted:
            return
        if name not in self._sounds:
            return

        now = pygame.time.get_ticks()
        cooldown = self._COOLDOWNS_MS.get(name, 150)
        last = self._last_play.get(name, 0)
        if now - last < cooldown:
            return

        self._sounds[name].play()
        self._last_play[name] = now
