"""The frame picker of the Phase 7 animation."""

from pathlib import Path

import pytest

from gnc.animate_7d import pick_frames


def test_pick_frames_ends_on_the_last_frame() -> None:
    """Every n-th frame, with the last one appended when the stride skips it."""
    frames = [Path(f"{i:06d}.png") for i in range(1, 11)]
    assert pick_frames(frames, 4) == [frames[0], frames[4], frames[8], frames[9]]
    assert pick_frames(frames, 3) == frames[::3]  # 1, 4, 7, 10: already ends on the last one
    assert pick_frames([], 5) == []


def test_pick_frames_rejects_a_zero_stride() -> None:
    """A stride below one is an error, not an empty animation."""
    with pytest.raises(ValueError):
        pick_frames([Path("000001.png")], 0)
