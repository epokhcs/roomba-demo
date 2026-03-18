import numpy as np
import pytest
import pygame

from src.recorder import VideoRecorder, _ffmpeg_available, _surface_to_rgb


@pytest.fixture(autouse=True)
def _init_pygame():
    """Ensure pygame display is initialised for surface operations."""
    pygame.init()
    pygame.display.set_mode((2, 2), pygame.HIDDEN)
    yield
    pygame.quit()


needs_ffmpeg = pytest.mark.skipif(
    not _ffmpeg_available(), reason="ffmpeg not installed"
)


class TestSurfaceConversion:
    def test_output_length(self):
        surface = pygame.Surface((4, 3))
        surface.fill((255, 0, 0))
        raw = _surface_to_rgb(surface)
        # RGB24: 3 bytes per pixel, no padding
        assert len(raw) == 4 * 3 * 3

    def test_nonzero_output(self):
        surface = pygame.Surface((8, 8))
        surface.fill((0, 128, 255))
        raw = _surface_to_rgb(surface)
        assert any(b != 0 for b in raw)

    def test_dimensions_preserved(self):
        w, h = 16, 12
        surface = pygame.Surface((w, h))
        surface.fill((100, 200, 50))
        raw = _surface_to_rgb(surface)
        assert len(raw) == w * h * 3


class TestVideoRecorder:
    def test_initial_state(self):
        rec = VideoRecorder(fps=30)
        assert not rec.recording

    def test_stop_without_start_returns_none(self):
        rec = VideoRecorder(fps=30)
        assert rec.stop() is None

    def test_note_sound_ignored_when_not_recording(self):
        rec = VideoRecorder(fps=30)
        rec.note_sound("bump")  # Should not raise

    def test_capture_frame_ignored_when_not_recording(self):
        rec = VideoRecorder(fps=30)
        surface = pygame.Surface((8, 8))
        rec.capture_frame(surface)  # Should not raise

    @needs_ffmpeg
    def test_start_sets_recording(self):
        rec = VideoRecorder(fps=30)
        rec.start((8, 8))
        assert rec.recording
        # Cleanup: stop without frames
        rec.stop()

    @needs_ffmpeg
    def test_stop_with_no_frames_returns_none(self):
        rec = VideoRecorder(fps=30)
        rec.start((8, 8))
        result = rec.stop()
        assert result is None
        assert not rec.recording

    @needs_ffmpeg
    def test_capture_and_stop_produces_mp4(self, tmp_path, monkeypatch):
        # Redirect output to tmp_path
        monkeypatch.setattr(
            "src.recorder.os.path.dirname",
            lambda p: str(tmp_path),
        )
        rec = VideoRecorder(fps=30)
        # ffmpeg requires even dimensions for yuv420p
        rec.start((8, 8))
        surface = pygame.Surface((8, 8))
        surface.fill((100, 200, 50))
        for _ in range(5):
            rec.capture_frame(surface)
        path = rec.stop()
        assert path is not None
        assert path.endswith(".mp4")
        assert os.path.getsize(path) > 0

    @needs_ffmpeg
    def test_capture_with_sound_events(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "src.recorder.os.path.dirname",
            lambda p: str(tmp_path),
        )
        rec = VideoRecorder(fps=30)
        rec.start((8, 8))
        surface = pygame.Surface((8, 8))
        surface.fill((50, 50, 50))
        rec.capture_frame(surface)
        rec.note_sound("bump")
        rec.capture_frame(surface)
        rec.note_sound("dirt")
        for _ in range(3):
            rec.capture_frame(surface)

        samples = {
            "bump": np.zeros((100, 2), dtype=np.int16),
            "dirt": np.ones((50, 2), dtype=np.int16) * 1000,
        }
        path = rec.stop(sound_samples=samples)
        assert path is not None
        assert path.endswith(".mp4")
        assert os.path.getsize(path) > 0

    @needs_ffmpeg
    def test_recording_cleans_up_temp_files(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            "src.recorder.os.path.dirname",
            lambda p: str(tmp_path),
        )
        rec = VideoRecorder(fps=30)
        rec.start((8, 8))
        surface = pygame.Surface((8, 8))
        for _ in range(3):
            rec.capture_frame(surface)
        path = rec.stop()
        assert path is not None
        # The temp video file should be cleaned up
        import glob
        tmp_mp4s = glob.glob("/tmp/tmp*.mp4")
        # Our specific temp file shouldn't exist (it was moved)
        assert not os.path.exists(rec._tmp_video)


import os
