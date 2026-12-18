from pathlib import Path

import av
import numpy as np
from PIL import Image
from video_embeddings import decode_frames_at, normalize, preprocess


class TestPreprocess:
    def test_output_is_normalized_224_crop(self) -> None:
        pixels = preprocess(Image.new("RGB", (640, 480), (124, 116, 104)))
        assert pixels.shape == (3, 224, 224)
        # ImageNet mean color maps to about zero
        assert np.abs(pixels).max() < 0.02


class TestNormalize:
    def test_rows_have_unit_length(self) -> None:
        vectors = normalize(np.array([[3.0, 4.0], [0.0, 2.0]]))
        assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


class TestDecodeFramesAt:
    def test_returns_the_frame_shown_at_each_time(self, tmp_path: Path) -> None:
        path = tmp_path / "video.mp4"
        with av.open(str(path), mode="w") as container:
            stream = container.add_stream("mpeg4", rate=10)
            stream.cctx.width = 64
            stream.cctx.height = 48
            stream.cctx.pix_fmt = "yuv420p"
            for index in range(10):
                image = np.full((48, 64, 3), index * 25, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(image, format="rgb24")
                container.mux(stream.encode(frame))
            container.mux(stream.encode(None))
        images = decode_frames_at(path, [0.0, 0.42, 0.9])
        brightness = {time: np.asarray(image).mean() for time, image in images.items()}
        assert abs(brightness[0.0] - 0) < 5
        assert abs(brightness[0.42] - 100) < 5
        assert abs(brightness[0.9] - 225) < 5
