"""Codec selection for offline export. No capture-side dependencies."""
from contextlib import ExitStack, closing
from io import BytesIO

import av
from av.codec.hwaccel import hwdevices_available

from .raw import decode


def probe_encoder(config, shapes, fps):
    # Open every camera together: drivers can limit the number of concurrent sessions.
    with ExitStack() as stack:
        for height, width, _ in shapes:
            out = stack.enter_context(av.open(BytesIO(), "w", format="mp4"))
            stream = out.add_stream(config.vcodec, fps, options=config.get_codec_options(3, as_strings=True))
            stream.width, stream.height, stream.pix_fmt = width, height, config.pix_fmt
            out.mux(stream.encode(av.VideoFrame(width, height, config.pix_fmt)))
            out.mux(stream.encode())


def select_codecs(sources, fps, cpu=False):
    from lerobot.configs.video import RGBEncoderConfig

    decoder = None
    encoder = None
    if not cpu:
        devices = hwdevices_available()
        for device in ("cuda", "d3d11va", "vaapi", "videotoolbox"):
            if device not in devices:
                continue
            try:
                # All sources share camera shapes. Later codec failures still trigger a clean retry.
                source = sources[0]
                for camera, shape in source.shapes.items():
                    with closing(decode(source.path / f"{camera}.mp4", shape, device)) as frames:
                        next(frames).to_ndarray(format="rgb24")
            except (av.FFmpegError, RuntimeError, OSError, ValueError, StopIteration, NotImplementedError):
                continue
            decoder = device
            break

        for codec in ("h264_nvenc", "h264_qsv", "h264_videotoolbox"):
            if codec not in av.codecs_available:
                continue
            try:
                candidate = RGBEncoderConfig(vcodec=codec, crf=16, extra_options={"bf": "0"})
                probe_encoder(candidate, sources[0].shapes.values(), fps)
            except (av.FFmpegError, RuntimeError, OSError, ValueError, NotImplementedError):
                continue
            encoder = candidate
            break
    if encoder is None:
        encoder = RGBEncoderConfig(vcodec="h264", crf=16, preset="veryfast", extra_options={"bf": "0"})
    return decoder, encoder


def mode_label(decoder, encoder):
    dec = "GPU " + ("NVDEC" if decoder == "cuda" else decoder) if decoder else "CPU"
    enc = "CPU H.264" if encoder.vcodec == "h264" else "GPU " + encoder.vcodec.removeprefix("h264_").upper()
    return f"解码 {dec} · 编码 {enc}"
