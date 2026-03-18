"""Video recorder for the Roomba simulator.

Captures pygame frames via an ffmpeg subprocess and renders sound events
into a synchronized audio track, producing an H.264 MP4 file in ``videos/``.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import wave
from datetime import datetime

import numpy as np
import pygame

from .sounds import SAMPLE_RATE

_FFMPEG = shutil.which("ffmpeg")


def _ffmpeg_available() -> bool:
    return _FFMPEG is not None


def _surface_to_rgb(surface: pygame.Surface) -> bytes:
    """Convert a pygame Surface to raw RGB24 top-down bytes."""
    # surfarray gives (W, H, 3); transpose to (H, W, 3) for row-major
    arr = pygame.surfarray.pixels3d(surface)
    return np.ascontiguousarray(arr.transpose(1, 0, 2)).tobytes()


class VideoRecorder:
    """Captures pygame frames and sound events to produce an MP4 file.

    Requires ``ffmpeg`` on ``$PATH``.

    Usage::

        rec = VideoRecorder(fps=30)
        rec.start(screen.get_size())
        ...
        rec.capture_frame(screen)
        rec.note_sound("bump")
        ...
        path = rec.stop(sound.get_samples())  # -> "videos/recording_….mp4"
    """

    def __init__(self, fps: int = 30) -> None:
        self._fps = fps
        self._recording = False
        self._sound_events: list[tuple[int, str]] = []
        self._frame_count = 0
        self._width = 0
        self._height = 0
        self._proc: subprocess.Popen | None = None
        self._tmp_video: str = ""

    @property
    def recording(self) -> bool:
        return self._recording

    def start(self, size: tuple[int, int]) -> None:
        """Begin capturing. Does nothing if ffmpeg is unavailable."""
        if not _ffmpeg_available():
            print("ffmpeg not found — recording disabled")
            return

        self._width, self._height = size
        self._sound_events = []
        self._frame_count = 0

        # Temp file for video-only pass
        fd, self._tmp_video = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)

        self._proc = subprocess.Popen(
            [
                _FFMPEG,
                "-y",
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "-s", f"{self._width}x{self._height}",
                "-r", str(self._fps),
                "-i", "-",
                "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v", "libx264",
                "-pix_fmt", "yuv420p",
                "-preset", "fast",
                "-crf", "23",
                "-an",
                self._tmp_video,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._recording = True

    def capture_frame(self, surface: pygame.Surface) -> None:
        """Pipe one frame to ffmpeg."""
        if not self._recording or self._proc is None:
            return
        try:
            self._proc.stdin.write(_surface_to_rgb(surface))
        except (BrokenPipeError, OSError):
            self._recording = False
            stderr = self._proc.stderr.read().decode(errors="replace") if self._proc.stderr else ""
            if stderr:
                print(f"Recording failed: {stderr[-200:]}")
            return
        self._frame_count += 1

    def note_sound(self, name: str) -> None:
        """Record that sound *name* should play at the current frame."""
        if not self._recording:
            return
        self._sound_events.append((self._frame_count, name))

    def stop(
        self, sound_samples: dict[str, np.ndarray] | None = None
    ) -> str | None:
        """Finish recording, mux audio, save final MP4 to ``videos/``.

        *sound_samples* maps sound name -> int16 stereo numpy array (N, 2).
        Returns the path to the saved file, or ``None`` on failure.
        """
        if not self._recording or self._proc is None:
            return None
        self._recording = False

        # Close ffmpeg stdin and wait
        self._proc.stdin.close()
        stderr = self._proc.stderr.read() if self._proc.stderr else b""
        self._proc.wait()
        if self._proc.returncode != 0 and stderr:
            print(f"ffmpeg encode warning: {stderr.decode(errors='replace')[-200:]}")
        self._proc = None

        if self._frame_count == 0:
            self._cleanup_tmp()
            return None

        # Determine output path
        videos_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), "videos"
        )
        os.makedirs(videos_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        final_path = os.path.join(videos_dir, f"recording_{stamp}.mp4")

        # Render audio and mux
        has_audio = bool(sound_samples and self._sound_events)
        tmp_wav = ""
        if has_audio:
            tmp_wav = self._render_wav(sound_samples)

        if has_audio and tmp_wav:
            # Mux video + audio into final MP4
            ret = subprocess.run(
                [
                    _FFMPEG,
                    "-y",
                    "-i", self._tmp_video,
                    "-i", tmp_wav,
                    "-c:v", "copy",
                    "-c:a", "aac",
                    "-b:a", "128k",
                    "-shortest",
                    final_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if ret.returncode != 0:
                # Fallback: save video-only
                shutil.move(self._tmp_video, final_path)
        else:
            # No audio — just move the video file
            shutil.move(self._tmp_video, final_path)

        # Cleanup
        self._cleanup_tmp()
        if tmp_wav and os.path.exists(tmp_wav):
            os.unlink(tmp_wav)
        self._sound_events = []

        # Create GIF from video
        gif_path = self._create_gif(final_path)
        if gif_path:
            print(f"✅ GIF saved: {gif_path}")

        return final_path

    # ------------------------------------------------------------------
    def _render_wav(
        self, samples: dict[str, np.ndarray]
    ) -> str:
        """Mix recorded sound events into a WAV temp file."""
        duration_samples = int(self._frame_count / self._fps * SAMPLE_RATE)
        if duration_samples == 0:
            return ""

        mix = np.zeros((duration_samples, 2), dtype=np.float64)

        for frame_idx, name in self._sound_events:
            if name not in samples:
                continue
            clip = samples[name]  # (N, 2) int16
            start = int(frame_idx / self._fps * SAMPLE_RATE)
            end = min(start + len(clip), duration_samples)
            length = end - start
            if length <= 0:
                continue
            mix[start:end] += clip[:length].astype(np.float64)

        mix = np.clip(mix, -32767, 32767).astype(np.int16)

        fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        with wave.open(tmp_wav, "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(mix.tobytes())
        return tmp_wav

    def _cleanup_tmp(self) -> None:
        if self._tmp_video and os.path.exists(self._tmp_video):
            os.unlink(self._tmp_video)
        self._tmp_video = ""

    def _create_gif(self, video_path: str) -> str | None:
        """Convert MP4 video to GIF using ffmpeg."""
        if not _ffmpeg_available() or not os.path.exists(video_path):
            return None

        # Generate GIF path (same name as video, .gif extension)
        gif_path = video_path.rsplit(".", 1)[0] + ".gif"

        # Use ffmpeg to convert MP4 to GIF with palette optimization
        # First pass: generate palette
        palette_fd, palette_path = tempfile.mkstemp(suffix=".png")
        os.close(palette_fd)

        try:
            # Generate optimized palette
            subprocess.run(
                [
                    _FFMPEG,
                    "-y",
                    "-i", video_path,
                    "-vf", "fps=15,scale=800:-1:flags=lanczos,palettegen=max_colors=256",
                    palette_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )

            # Create GIF using the palette
            subprocess.run(
                [
                    _FFMPEG,
                    "-y",
                    "-i", video_path,
                    "-i", palette_path,
                    "-filter_complex", "fps=15,scale=800:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                    gif_path,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=True,
            )

            return gif_path

        except subprocess.CalledProcessError:
            return None
        finally:
            if os.path.exists(palette_path):
                os.unlink(palette_path)
