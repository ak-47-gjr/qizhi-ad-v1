# -*- coding: utf-8 -*-
"""在超算上解包 Omni-AD-30：外层 zip → 内层 split zip（未加密）→ 全部文件。
用法: python extract_data.py <外层zip> <输出根目录>
"""
import zipfile, struct, zlib, os, sys, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
OUTER = sys.argv[1]
DEST = sys.argv[2]

z = zipfile.ZipFile(OUTER)
names = [n for n in z.namelist() if n.lower().endswith(".zip.001") or n.lower().endswith(".zip.002")]
names.sort()
streams = [z.open(n) for n in names]
print("volumes:", names)
si = 0

def more(n=8_000_000):
    global si
    got = False
    while n > 0 and si < len(streams):
        d = streams[si].read(n)
        if not d:
            si += 1
            continue
        pending.extend(d)
        n -= len(d)
        got = True
    return got

def ensure(n):
    while len(pending) < n:
        if not more():
            return False
    return True

pending = bytearray()
scan = 0
t0 = time.time()
n_files = 0
while True:
    i = pending.find(b"PK\x03\x04", scan)
    while i < 0:
        scan = max(scan, max(0, len(pending) - 3))
        if not more():
            break
        i = pending.find(b"PK\x03\x04", scan)
    if i < 0:
        break
    if not ensure(i + 30):
        break
    comp = struct.unpack_from("<H", pending, i + 8)[0]
    csize = struct.unpack_from("<I", pending, i + 18)[0]
    nlen = struct.unpack_from("<H", pending, i + 26)[0]
    elen = struct.unpack_from("<H", pending, i + 28)[0]
    hlen = i + 30 + nlen + elen
    if not ensure(hlen):
        break
    raw_name = bytes(pending[i + 30:i + 30 + nlen])
    try:
        name = raw_name.decode("utf-8")
    except UnicodeDecodeError:
        name = raw_name.decode("gbk", "replace")
    name = name.replace("\\", "/")
    def consume(upto):
        global scan
        del pending[:upto]
        scan = 0
    if name.endswith("/") and csize == 0:
        os.makedirs(os.path.join(DEST, name), exist_ok=True)
        consume(hlen)
        continue
    if not ensure(hlen + csize):
        break
    blob = bytes(pending[hlen:hlen + csize])
    raw = zlib.decompressobj(-15).decompress(blob) if comp == 8 else blob
    outp = os.path.join(DEST, name)
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "wb") as f:
        f.write(raw)
    n_files += 1
    consume(hlen + csize)
    if n_files % 500 == 0:
        print(f"[{time.time()-t0:7.1f}s] files={n_files}", flush=True)
print(f"DONE files={n_files} elapsed={time.time()-t0:.0f}s", flush=True)
