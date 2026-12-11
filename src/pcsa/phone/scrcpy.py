"""Frames from scrcpy's video stream: many frames a second instead of one `screencap` (0.6-2 s on the moto g play).

pcsa runs scrcpy's own server on the phone (the `scrcpy-server` of the pinned scrcpy, `.tools/scrcpy`), with no
control, no audio and a raw H.264 stream, reads it through an adb forward and decodes it with PyAV on a thread. The
encoder sends a frame only when the screen changes, so the newest decoded frame is the screen as it is now. Recent
frames stay in a ring buffer for the readers that look between action screens.
"""

from __future__ import annotations

import collections
import contextlib
import socket
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pcsa.common import log
from pcsa.common.clock import Clock
from pcsa.common.errors import Transient

SERVER_ON_PHONE = "/data/local/tmp/scrcpy-server-pcsa.jar"
SCRCPY_VERSION = "5.0.1"  # the server checks that the client names its own version
SCID = 0x70C5A001  # fixed: one pcsa stream per phone
READ_CHUNK = 1 << 16
CONNECT_TRIES = 50
PORT = 27183  # local end of the adb forward
KEEP = 90  # recent frames kept (6 s at 15 a second) for the readers between action screens
BIT_RATE = 8_000_000
RESTART_S = 10.0  # a stream that stopped is started again at most this often


@dataclass(frozen=True)
class StreamFrame:
    image: np.ndarray  # BGR
    at: float  # clock time it was decoded


class ScrcpyStream:
    """The phone's screen as a stream of decoded frames. `start` launches it; `latest` is the screen now."""

    def __init__(self, adb: Path, serial: str, clock: Clock, max_fps: int, port: int = PORT) -> None:
        self.adb, self.serial, self.clock = adb, serial, clock
        self.port, self.max_fps, self.bit_rate = port, max_fps, BIT_RATE
        self.frames: collections.deque[StreamFrame] = collections.deque(maxlen=KEEP)
        self.changed = threading.Condition()
        self.server: subprocess.Popen | None = None
        self.sock: socket.socket | None = None
        self.thread: threading.Thread | None = None
        self.error: str | None = None
        self.decoded = 0

    def _adb(self, *args: str, timeout: float = 20) -> None:
        subprocess.run([str(self.adb), "-s", self.serial, *args], check=True, capture_output=True, timeout=timeout)

    def start(self, server_jar: Path) -> None:
        self._adb("push", str(server_jar), SERVER_ON_PHONE)
        self._adb("forward", f"tcp:{self.port}", f"localabstract:scrcpy_{SCID:08x}")
        args = [
            f"scid={SCID:08x}", "log_level=warn", "tunnel_forward=true", "audio=false", "control=false",
            "cleanup=true", "raw_stream=true", "send_dummy_byte=true", "video_codec=h264", f"max_fps={self.max_fps}",
            f"video_bit_rate={self.bit_rate}", "power_off_on_close=false",
        ]  # fmt: skip
        server = f"CLASSPATH={SERVER_ON_PHONE} app_process / com.genymobile.scrcpy.Server {SCRCPY_VERSION}"
        command = f"{server} {' '.join(args)}"
        self.server = subprocess.Popen(
            [str(self.adb), "-s", self.serial, "shell", command], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )
        self.sock = self._connect()
        self.thread = threading.Thread(target=self._decode, name="scrcpy-decode", daemon=True)
        self.thread.start()
        log.event("scrcpy_started", port=self.port, max_fps=self.max_fps)

    def _connect(self) -> socket.socket:
        for _ in range(CONNECT_TRIES):  # adb accepts before the server listens: wait for the server's one byte
            try:
                sock = socket.create_connection(("127.0.0.1", self.port), timeout=5)
                if sock.recv(1):
                    sock.settimeout(None)
                    return sock
                sock.close()
            except OSError:
                pass
            if self.server is not None and self.server.poll() is not None:
                raise Transient(f"scrcpy server exited: {self.server_error()}")
            self.clock.sleep(0.1)
        raise Transient("scrcpy server did not open its socket")

    def _decode(self) -> None:
        import av

        codec = av.CodecContext.create("h264", "r")
        try:
            assert self.sock is not None
            while True:
                data = self.sock.recv(READ_CHUNK)
                if not data:
                    raise ConnectionError("stream closed")
                for packet in codec.parse(data):
                    for frame in codec.decode(packet):
                        image = frame.to_ndarray(format="bgr24")
                        with self.changed:
                            self.frames.append(StreamFrame(image, self.clock.now()))
                            self.decoded += 1
                            self.changed.notify_all()
        except Exception as error:  # noqa: BLE001 (the reader thread reports why it stopped; capture falls back)
            self.error = f"{type(error).__name__}: {error}"
            log.warning("scrcpy_stopped", error=self.error)

    def server_error(self) -> str:
        if self.server is None or self.server.poll() is None or self.server.stderr is None:
            return ""
        return self.server.stderr.read().decode("utf-8", "replace")[-500:]

    @property
    def alive(self) -> bool:
        return self.thread is not None and self.thread.is_alive() and self.error is None

    def latest(self, wait_s: float = 2.0) -> StreamFrame | None:
        """The newest frame; waits up to `wait_s` for the first one."""
        with self.changed:
            if not self.frames:
                self.changed.wait(wait_s)
            return self.frames[-1] if self.frames else None

    def since(self, at: float) -> list[StreamFrame]:
        """Frames decoded after `at`, oldest first (the readers between action screens)."""
        with self.changed:
            return [f for f in self.frames if f.at > at]

    def stop(self) -> None:
        for close in (lambda: self.sock and self.sock.close(), lambda: self.server and self.server.kill()):
            with contextlib.suppress(OSError):
                close()
        with contextlib.suppress(subprocess.SubprocessError, OSError):
            self._adb("forward", "--remove", f"tcp:{self.port}", timeout=5)
