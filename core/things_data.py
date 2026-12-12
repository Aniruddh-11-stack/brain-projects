"""THINGS-EEG2 (Gifford et al., 2022; CC BY 4.0): EEG while watching photos of objects.

The photos themselves may be used for research but not shared, so never commit them.
"""
import hashlib
import http.client
import io
import os
import pickle
import pickletools
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

FOLDER = Path(os.environ.get("THINGS_FOLDER", Path.home() / "mne_data" / "things-eeg2"))
# name: (address, checksum method, checksum published by the host)
FILES = {
    "image_metadata.npy": ("https://osf.io/download/qkgtf/", "sha256",
                           "681a75633c59a356a66ca19a277429c1d48a00a98405ff96e53ee0b9f00b397c"),
    "test_images.zip": ("https://osf.io/download/znu7b/", "sha256",
                        "57ed472cd88f68ccf88e9ecbadf3da91ac222d8548684d5680be95bcf47ec14a"),
    "training_images.zip": ("https://osf.io/download/3v527/", "sha256",
                            "dc9cc627141ba230641f729f84b80eb01f0a963d288c971eefcf76b4a7581f3a"),
    "sub-01.zip": ("https://ndownloader.figshare.com/files/33244238", "md5",
                   "8106d6ce580943e11967e84b74bd8387"),
}


def _open(url, first, last):
    headers = {"Range": f"bytes={first}-{last}"}
    return urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60)


def _piece(url, first, last, tries=12):
    for attempt in range(tries):
        try:
            with _open(url, first, last) as reply:
                data = reply.read()
            if reply.status == 206 and len(data) == last - first + 1:
                return first, data
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(min(2**attempt, 60))
    raise OSError(f"{url}: bytes {first}-{last} failed {tries} times")


def download(name, connections=8, piece=8_000_000):
    """One file, in parallel pieces written straight to disk, then checked.

    Finished pieces are listed in a ``.done`` file, so running it again carries on.
    """
    url, method, digest = FILES[name]
    target, part, done = (FOLDER / f"{name}{end}" for end in ("", ".part", ".done"))
    if target.exists():
        return target
    FOLDER.mkdir(parents=True, exist_ok=True)
    with _open(url, 0, 0) as reply:
        size = int(reply.headers["Content-Range"].split("/")[1])
    have = set(map(int, done.read_text().split())) if done.exists() and part.exists() else set()
    if not have:
        part.write_bytes(b"")
        done.write_text("")
    starts = [s for s in range(0, size, piece) if s not in have]
    began, got = time.time(), 0
    print(f"{name}: {size / 1e9:.2f} GB, {len(have)} pieces already here", flush=True)
    with ThreadPoolExecutor(connections) as pool, open(part, "r+b") as out, open(done, "a") as log:
        # Queued a few at a time: finished pieces would otherwise pile up in memory.
        for i in range(0, len(starts), 4 * connections):
            jobs = [pool.submit(_piece, url, s, min(s + piece, size) - 1) for s in starts[i:i + 4 * connections]]
            for job in as_completed(jobs):
                first, data = job.result()
                out.seek(first)
                out.write(data)
                out.flush()
                log.write(f"{first}\n")
                log.flush()
                got += len(data)
            print(f"{name}: {(len(have) * piece + got) / size:.0%}, {got / 1e6 / (time.time() - began):.1f} MB/s", flush=True)
    check = hashlib.new(method)
    with open(part, "rb") as file:
        while block := file.read(1 << 24):
            check.update(block)
    done.unlink()
    if check.hexdigest() != digest:
        raise OSError(f"{name}: checksum mismatch; run again to start this file over")
    part.replace(target)
    print(f"{name}: complete, checksum correct", flush=True)
    return target


class _PlainNumpy(pickle.Unpickler):
    """The recordings are pickles, which can run code. This one only builds numpy arrays."""

    ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"), ("numpy", "dtype"),
               ("numpy.core.multiarray", "scalar")}

    def find_class(self, module, name):
        if (module, name) not in self.ALLOWED:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed")
        return super().find_class(module.replace("numpy.core", "numpy._core"), name)


def _plain(stream):
    np.lib.format.read_magic(stream)
    np.lib.format.read_array_header_1_0(stream)
    return _PlainNumpy(stream).load().item()


def image_list():
    """{"train" or "test": [(object folder, file name), ...]} in the order of the event codes."""
    with open(FOLDER / "image_metadata.npy", "rb") as file:
        data = _plain(file)
    return {s: list(zip(data[f"{s}_img_concepts"], data[f"{s}_img_files"])) for s in ("train", "test")}


def unpack(name):
    """Extract one downloaded archive next to it (once)."""
    with zipfile.ZipFile(FOLDER / name) as archive:
        for item in archive.infolist():
            target = FOLDER / item.filename
            if not item.is_dir() and not (target.exists() and target.stat().st_size == item.file_size):
                archive.extract(item, FOLDER)


def open_recording(file):
    """(data as a read-only memory map (channels, samples), the other fields).

    A session is 2.8 GB, so its samples stay on disk: they are located in the file and
    mapped, and everything else is unpickled with the samples taken out.
    """
    with open(file, "rb") as stream:
        np.lib.format.read_magic(stream)
        np.lib.format.read_array_header_1_0(stream)
        base = stream.tell()
        head = stream.read(4000)
        ops = []
        try:
            for op in pickletools.genops(head):
                ops.append(op)
        except ValueError:
            pass  # reached the samples, which are longer than ``head``
        texts = [str(a) for _, a, _ in ops]
        assert "raw_eeg_data" in texts and texts[-1] == "None"
        at = texts.index("raw_eeg_data")
        rows, columns = [op for op in ops[at:] if op[0].name in ("BININT1", "BININT2", "BININT")][2:4]
        assert "f8" in texts[at:] and not any(op[0].name == "NEWTRUE" for op in ops[-2:])
        start = ops[-1][2] + 1  # the opcode after the last readable one holds the samples
        width = {b"B": 4, b"\x8e": 8}[head[start:start + 1]]
        length = int.from_bytes(head[start + 1:start + 1 + width], "little")
        assert length == rows[1] * columns[1] * 8
        samples = start + 1 + width
        # The same pickle with a (0, 0) array in place of the samples.
        small = bytearray(head[:samples])
        small[start + 1:] = bytes(width)
        for op, _, position in (rows, columns):
            size = {"BININT1": 1, "BININT2": 2, "BININT": 4}[op.name]
            small[position + 1:position + 1 + size] = bytes(size)
        stream.seek(base + samples + length)
        fields = _PlainNumpy(io.BytesIO(bytes(small) + stream.read())).load().item()
    data = np.memmap(file, "<f8", "r", offset=base + samples, shape=(rows[1], columns[1]))
    return data, {k: v for k, v in fields.items() if k != "raw_eeg_data"}


def events(data, fields):
    """(sample, code) of every photo: the stimulus channel's changes away from zero."""
    stim = np.asarray(data[fields["ch_names"].index("stim")])
    at = np.flatnonzero(np.diff(stim) > 0) + 1
    return at, stim[at].astype(int)
