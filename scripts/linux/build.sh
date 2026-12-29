#!/bin/bash
# Makes the kernels and the first programs of the Linux that `cargo xtask vm` starts, for `ROOTSTOCK_LINUX`:
#
#   scripts/linux/build.sh DIRECTORY
#
# DIRECTORY gets Image-16k, Image-4k, Image-4k-48 and initramfs.cpio. It takes some fifteen minutes on four CPUs, and needs curl, clang, lld, make, flex, bison,
# bc, perl, cpio, xz and binutils, on Linux of any kind of CPU. Linux and BusyBox come from their own makers' places, as they are, each by the
# checksum below. Both are under the GPL, version 2: whoever hands the files on hands on the sources too.
set -euo pipefail

linux=6.18.71
linux_sum=d11c81147c62c5e79497a5b21c53e157cc76ffca768b677f52d8433664896536
# busybox-static 1.38.0-3 of Debian for arm64, by the name that its archive of all versions has for it.
busybox=272b2489a87460ace0040028c6aeed79117df345
busybox_sum=632371234bdd7cb12a8e6d60d38e922e6cf6a1d72df15ea17220a18f929dc1c5

[ $# = 1 ] || { sed -n '2,8s/^# \{0,1\}//p' "$0"; exit 2; }
from=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
to=$(cd "$1" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fetch() { # URL SUM FILE
  curl --fail --silent --show-error --location --retry 5 --output "$3" "$1"
  echo "$2  $3" | sha256sum --check --quiet
}

fetch "https://cdn.kernel.org/pub/linux/kernel/v${linux%%.*}.x/linux-$linux.tar.xz" "$linux_sum" "$work/linux.tar.xz"
mkdir "$work/linux"
tar xJf "$work/linux.tar.xz" -C "$work/linux" --strip-components=1

# No name of the machine that built it, and no time: the same files each time.
export ARCH=arm64 LLVM=1 KBUILD_BUILD_USER=rootstock KBUILD_BUILD_HOST=rootstock KBUILD_BUILD_TIMESTAMP=2026-01-01
for size in 16k 4k 4k-48; do
  out=$work/$size
  mkdir "$out"
  # With 47 bits of address or fewer a machine stays as it is, and Linux offers 39 below that with 4 KiB. With 48, which most distributions
  # have, it becomes a wide one.
  case $size in
    16k) echo "CONFIG_ARM64_16K_PAGES=y"; echo "CONFIG_ARM64_VA_BITS_47=y" ;;
    4k) echo "CONFIG_ARM64_4K_PAGES=y"; echo "CONFIG_ARM64_VA_BITS_39=y" ;;
    4k-48) echo "CONFIG_ARM64_4K_PAGES=y"; echo "CONFIG_ARM64_VA_BITS_48=y" ;;
  esac > "$work/size"
  cat "$from/config" "$work/size" > "$work/wanted"
  make -s -C "$work/linux" O="$out" KCONFIG_ALLCONFIG="$work/wanted" allnoconfig
  # What a kernel doesn't know, or drops for want of something else, is only left out there.
  while read -r line; do
    grep -qxF "$line" "$out/.config" || { echo "$0: the kernel didn't take $line" >&2; exit 1; }
  done < <(grep '^CONFIG' "$work/wanted")
  make -s -C "$work/linux" O="$out" -j"$(nproc)" Image
  cp "$out/arch/arm64/boot/Image" "$to/Image-$size"
done

root=$work/root
mkdir -p "$root"/{bin,dev,proc,sys,tmp}
fetch "https://snapshot.debian.org/file/$busybox" "$busybox_sum" "$work/busybox.deb"
ar p "$work/busybox.deb" data.tar.xz | tar xJO ./usr/bin/busybox > "$root/bin/busybox"
cp "$from/init" "$root/init"
(cd "$from/../.." && rustc --edition=2024 -O -Cpanic=abort -Cstrip=symbols -Clinker=rust-lld --target=aarch64-unknown-linux-musl \
  -o "$root/bin/guest-tests" "$from/tests.rs")
chmod 755 "$root/init" "$root"/bin/*
find "$root" -exec touch -h -d 2026-01-01 {} +
(cd "$root" && find . | LC_ALL=C sort | cpio --quiet -o -H newc --owner=0:0 --reproducible) > "$to/initramfs.cpio"
ls -l "$to"
