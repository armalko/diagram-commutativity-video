"""Fetch official MOT17 train FRCNN images, once per video, with byte ranges."""
import argparse
import io
from pathlib import Path
import struct
import subprocess
from concurrent.futures import ThreadPoolExecutor
import zipfile
import zlib

from PIL import Image

BASE = Path(__file__).resolve().parents[1]
URL = 'https://motchallenge.net/data/MOT17.zip'
# Pinned to the official archive whose last 6.4 MB contain the ZIP64 directory.
TAIL_START, ZIP_LENGTH = 5853813979, 5860214001
COUNTS = {'09': 525, '02': 600, '13': 750, '05': 837, '10': 654, '11': 900, '04': 1050}


def get_bytes(path, start, end):
    """Obtain archive bytes [start, end), rejecting an ignored Range header."""
    length = end - start
    if not path.is_file() or path.stat().st_size != length:
        tmp = path.with_suffix('.download')
        subprocess.run(['curl', '-fsSL', '--retry', '3', '--max-time', '240',
                        '--max-filesize', str(length), '-r', f'{start}-{end-1}',
                        URL, '-o', str(tmp)], check=True)
        if tmp.stat().st_size != length:
            raise ValueError(f'Unexpected byte range size in {tmp}')
        tmp.replace(path)
    return path.read_bytes()


def fetch(seq, out, tail, entries):
    prefix = f'MOT17/train/MOT17-{seq}-FRCNN/img1/'
    images = [f for f in entries if f.filename.startswith(prefix) and f.filename.endswith('.jpg')]
    expected = {f'{n:06}.jpg' for n in range(1, COUNTS[seq] + 1)}
    if {Path(f.filename).name for f in images} != expected or len(images) != len(expected):
        raise ValueError(f'Incomplete frame list for {seq}')
    # Member offsets remain absolute. Reserve room for the final local header.
    start = min(f.header_offset for f in images)
    end = min(TAIL_START, max(f.header_offset + f.compress_size for f in images) + 513)
    chunk = get_bytes(out / f'{seq}.piece', start, end)
    if end == TAIL_START:
        chunk += tail
    folder = out / f'MOT17-{seq}'
    folder.mkdir(exist_ok=True)
    marker = folder.with_suffix('.done')
    marker.unlink(missing_ok=True)
    dims = set()
    for f in images:
        offset = f.header_offset - start
        if chunk[offset:offset+4] != b'PK\x03\x04':
            raise ValueError(f'Unexpected local ZIP header in {f.filename}')
        first = offset + 30 + sum(struct.unpack_from('<HH', chunk, offset + 26))
        data = chunk[first:first+f.compress_size]
        if f.compress_type == zipfile.ZIP_DEFLATED:
            data = zlib.decompress(data, -15)
        elif f.compress_type != zipfile.ZIP_STORED:
            raise ValueError(f'Unsupported compression in {f.filename}')
        if len(data) != f.file_size or zlib.crc32(data) != f.CRC:
            raise ValueError(f'CRC or size mismatch for {f.filename}')
        with Image.open(io.BytesIO(data)) as img:
            dims.add(img.size)
            img.draft('RGB', (64, 64))
            img.load()
        frame = folder / Path(f.filename).name
        if not frame.exists() or frame.read_bytes() != data:
            frame.write_bytes(data)
    if len(dims) != 1 or {p.name for p in folder.glob('*.jpg')} != expected:
        raise ValueError(f'Unexpected frames or resolutions in {folder}')
    result = f'{folder.name} {len(images)} frames {dims.pop()} CRC32 and JPEG decode OK'
    marker.write_text(result + '\n')
    print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sequences', nargs='*', help='Two-digit MOT17 sequence numbers (default all train)')
    parser.add_argument('--out', type=Path, default=BASE / '.work/lu/frames')
    parser.add_argument('--jobs', type=int, default=3)
    args = parser.parse_args()
    seqs = list(dict.fromkeys(args.sequences or COUNTS))
    if not set(seqs).issubset(COUNTS):
        parser.error(f'Choose from {list(COUNTS)}')
    args.out.mkdir(parents=True, exist_ok=True)
    tail_path = args.out / 'MOT17-central-directory.part'
    tail = get_bytes(tail_path, TAIL_START, ZIP_LENGTH)
    # Rebase the ZIP64 locator pointer for a tail-only in-memory archive.
    directory = bytearray(tail)
    locator = directory.rindex(b'PK\x06\x07')
    pointer = struct.unpack_from('<Q', directory, locator + 8)[0]
    struct.pack_into('<Q', directory, locator + 8, pointer - TAIL_START)
    cdoff = struct.unpack_from('<Q', directory, pointer - TAIL_START + 48)[0]
    struct.pack_into('<Q', directory, pointer - TAIL_START + 48, cdoff - TAIL_START)
    with zipfile.ZipFile(io.BytesIO(directory)) as z:
        entries = z.infolist()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(lambda seq: fetch(seq, args.out, tail, entries), seqs))


if __name__ == '__main__':
    main()
