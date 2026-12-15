"""Decode one upload in an isolated process with seekable, in-memory input."""
from __future__ import annotations

import io
import sys
from collections.abc import Iterator
from itertools import chain

import av

# These are self-contained media containers. Playlist and manifest demuxers do
# not belong on an upload endpoint.
INPUT_FORMATS = (
    "aac,ac3,aiff,amr,au,caf,flac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,mp3,ogg,wav"
)


def decode(raw: bytes, sample_rate: int, max_samples: int) -> Iterator[memoryview]:
    resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
    remaining = max_samples
    with av.open(
        io.BytesIO(raw),
        container_options={"format_whitelist": INPUT_FORMATS, "protocol_whitelist": ""},
    ) as container:
        if not container.streams.audio:
            return

        for frame in chain(container.decode(audio=0), (None,)):
            for converted in resampler.resample(frame):
                samples = min(converted.samples, remaining)
                yield memoryview(converted.planes[0])[: samples * 4]
                remaining -= samples
                if remaining == 0:
                    return


if __name__ == "__main__":
    rate, limit = map(int, sys.argv[1:])
    for chunk in decode(sys.stdin.buffer.read(), rate, limit):
        sys.stdout.buffer.write(chunk)
