#!/bin/bash
# kernels.sh DIR: standard arm64 kernels of several distributions, unpacked
mkdir -p "$1"; cd "$1"; get() { [ -s "$1.raw" ] || curl -fsSL --retry 5 -o "$1.raw" "$2" || echo "none: $1"; }
get alpine-virt https://dl-cdn.alpinelinux.org/alpine/latest-stable/releases/aarch64/netboot/vmlinuz-virt
get alpine-lts https://dl-cdn.alpinelinux.org/alpine/latest-stable/releases/aarch64/netboot/vmlinuz-lts
get ubuntu-2604 https://cloud-images.ubuntu.com/releases/26.04/release/unpacked/ubuntu-26.04-server-cloudimg-arm64-vmlinuz-generic
get fedora-45 https://dl.fedoraproject.org/pub/fedora/linux/releases/45/Everything/aarch64/os/images/pxeboot/vmlinuz
get debian-installer https://deb.debian.org/debian/dists/trixie/main/installer-arm64/current/images/netboot/debian-installer/arm64/linux
get openwrt https://downloads.openwrt.org/releases/25.12.7/targets/armsr/armv8/openwrt-25.12.7-armsr-armv8-generic-kernel.bin
p=$(curl -fsSL https://deb.debian.org/debian/dists/trixie/main/binary-arm64/Packages.xz | xz -d | sed -n 's/^Filename: \(.*linux-image-6[^ ]*arm64-16k_.*\)/\1/p' | tail -1); [ -s debian-16k.deb ] || curl -fsSL -o debian-16k.deb "https://deb.debian.org/debian/$p"
ar p debian-16k.deb data.tar.xz | tar xJO --wildcards './boot/vmlinuz-*' > debian-16k.raw
python3 - <<'P'
import glob, gzip, struct, subprocess, zlib
for f in sorted(glob.glob("*.raw")):
    d = open(f, "rb").read()
    for turn in range(4):
        if d[4:8] == b"zimg":
            at, n = struct.unpack("<II", d[8:16]); how = d[24:56].split(b"\0")[0].decode(); d = d[at:at + n]
            d = zlib.decompressobj(31).decompress(d) if how == "gzip" else subprocess.run({"zstd22": ["zstd", "-dc"], "zstd": ["zstd", "-dc"], "xzkern": ["xz", "-dc"], "xz": ["xz", "-dc"]}[how], input=d, capture_output=True).stdout
        elif d[:2] == b"\x1f\x8b": d = zlib.decompressobj(31).decompress(d)
        elif d[:4] == b"\x28\xb5\x2f\xfd": d = subprocess.run(["zstd", "-dc"], input=d, capture_output=True).stdout
        elif d[:2] == b"MZ" and d[56:60] != b"ARM\x64" and b".linux\0\0" in d[:4096]:
            h = d.index(b".linux\0\0"); n, _, size, at = struct.unpack("<IIII", d[h + 8:h + 24]); d = d[at:at + min(n, size)]
        else: break
    ok = d[56:60] == b"ARM\x64"; flags = struct.unpack("<Q", d[24:32])[0] if ok else 0
    print(f, len(d), "Image" if ok else d[:4], ["?", "4K", "16K", "64K"][flags >> 1 & 3])
    if ok: open(f[:-4] + ".Image", "wb").write(d)
P
