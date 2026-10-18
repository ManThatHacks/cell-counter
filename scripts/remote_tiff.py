"""Read part of a huge tiled TIFF over HTTP without downloading the whole file.

A file-like object that fetches only the byte ranges tifffile asks for, with a
small block cache. Standard library only.
"""
from __future__ import annotations

import io
import urllib.request


class HTTPRangeFile(io.RawIOBase):
    def __init__(self, url: str, block_size: int = 1 << 20, max_blocks: int = 512):
        self.url = url
        self.block_size = block_size
        self.max_blocks = max_blocks
        self.pos = 0
        self.cache: dict[int, bytes] = {}
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def _fetch(self, start: int, end: int) -> bytes:
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end - 1}"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return r.read()
            except OSError:
                if attempt == 4:
                    raise

    def _block(self, i: int) -> bytes:
        if i not in self.cache:
            if len(self.cache) >= self.max_blocks:
                self.cache.pop(next(iter(self.cache)))
            start = i * self.block_size
            self.cache[i] = self._fetch(start, min(start + self.block_size, self.size))
        return self.cache[i]

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = max(0, min(n, self.size - self.pos))
        if n == 0:
            return b""
        if n > 4 * self.block_size:  # large tile reads go straight to the server
            data = self._fetch(self.pos, self.pos + n)
        else:
            first, last = self.pos // self.block_size, (self.pos + n - 1) // self.block_size
            buf = b"".join(self._block(i) for i in range(first, last + 1))
            off = self.pos - first * self.block_size
            data = buf[off:off + n]
        self.pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)
