import io

import av
import numpy as np
import rerun.blueprint as rrb
from recordings import align_times, clip_video, layout, phase_breaks


def phase(index: int, name: str, t0_s: float, t1_s: float) -> dict:
    return {"phase_index": index, "phase": name, "t0_s": t0_s, "t1_s": t1_s}


class TestPhaseBreaks:
    def test_matches_shared_phases_in_real_order(self) -> None:
        real = [phase(0, "rest", 0.0, 1.0), phase(1, "reach", 1.0, 3.0)]
        sim = [
            phase(0, "rest", 0.0, 2.0),
            phase(1, "reach", 2.0, 6.0),
            phase(2, "grasp", 6.0, 7.0),
        ]
        sim_breaks, real_breaks = phase_breaks(real, sim)
        assert sim_breaks.tolist() == [0.0, 2.0, 6.0]
        assert real_breaks.tolist() == [0.0, 1.0, 3.0]


class TestAlignTimes:
    def test_stretches_inside_and_shifts_outside(self) -> None:
        sim_breaks = np.array([1.0, 3.0])
        real_breaks = np.array([2.0, 3.0])
        aligned = align_times(
            np.array([0.0, 1.0, 2.0, 3.0, 5.0]),
            sim_breaks,
            real_breaks,
        )
        assert aligned.tolist() == [1.0, 2.0, 2.5, 3.0, 5.0]

    def test_without_shared_phases_keeps_times(self) -> None:
        times = np.array([0.0, 1.0])
        assert align_times(times, np.array([]), np.array([])).tolist() == [0.0, 1.0]


class TestLayout:
    def test_builds_a_blueprint(self) -> None:
        blueprint = layout(
            {"real": "x/real/a/ep_0001", "sim": "x/sim/b/ep_0002"},
            {"actuator": ["gripper_open_pct"]},
            ["front"],
        )
        assert isinstance(blueprint, rrb.Blueprint)

    def test_without_cameras_and_with_several_quantities(self) -> None:
        blueprint = layout(
            {"real": "x/real/field/ep_0000"},
            {"position": ["altitude_m"], "actuator": ["thrust_pct"]},
            [],
        )
        assert isinstance(blueprint, rrb.Blueprint)


def write_video(frames: int, fps: int, keyframe_every: int) -> bytes:
    output = io.BytesIO()
    with av.open(output, "w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        context = stream.codec_context
        context.width, context.height, context.pix_fmt = 32, 32, "yuv420p"
        context.gop_size = keyframe_every
        for index in range(frames):
            image = np.full((32, 32, 3), index % 256, np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            container.mux(stream.encode(frame))
        container.mux(stream.encode())
    return output.getvalue()


def frame_times(video: bytes, *, keyframes_only: bool = False) -> list[float]:
    with av.open(io.BytesIO(video)) as container:
        stream = container.streams.video[0]
        return sorted(
            float(packet.pts * stream.time_base)
            for packet in container.demux(stream)
            if packet.pts is not None and (packet.is_keyframe or not keyframes_only)
        )


class TestClipVideo:
    def test_starts_at_the_keyframe_before_and_stops_at_the_end(self) -> None:
        video = write_video(frames=100, fps=10, keyframe_every=10)
        keyframe_s = max(t for t in frame_times(video, keyframes_only=True) if t <= 2.5)
        clip, clip_start_s = clip_video(io.BytesIO(video), 2.5, 4.0)
        assert clip_start_s == keyframe_s
        times = frame_times(clip)
        assert times[0] == 0.0
        assert len(times) == round((4.0 - keyframe_s) * 10)
