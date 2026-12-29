#!/bin/bash
# Makes a Debian 13 for arm64 that sets itself up: its standard kernel, as Debian has it, and its packages, whose programs don't run before that
# kernel does. `.github/workflows/debian.yml` starts it once a week.
#
#   scripts/debian/build.sh DIRECTORY
#
# DIRECTORY gets Image and initramfs.cpio, and keeps the packages for the next time. It needs curl, xz, cpio and binutils, and 700 MB of disk.
# `packages` has each package's place in Debian's archive of one day, and its checksum: the kernel, the system's base, and what apt installs then.
set -euo pipefail

archive=https://snapshot.debian.org/archive/debian/20261228T000000Z

[ $# = 1 ] || { sed -n '2,9s/^# \{0,1\}//p' "$0"; exit 2; }
from=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1/packages"
cd "$1"

while read -r _ sum path; do
  file=packages/${path##*/}
  if ! echo "$sum  $file" | sha256sum --check --status 2> /dev/null; then
    curl --fail --silent --show-error --location --retry 8 --retry-all-errors --output "$file" "$archive/${path//+/%2B}"
    echo "$sum  $file" | sha256sum --check --quiet
  fi
done < "$from/packages"
of() { sed -n "s|^$1 .*/||p" "$from/packages"; }

rm -rf kernel root
mkdir -p kernel root/{packages,proc,sys,dev,tmp,var/lib/dpkg/info,usr/{bin,sbin,lib}}
ln -s usr/bin usr/sbin usr/lib root/
ar p "packages/$(of kernel)" data.tar.xz | tar -C kernel -xJ --wildcards './boot/vmlinuz-*'
mv kernel/boot/vmlinuz-* Image
for package in $(of base); do
  ar p "packages/$package" data.tar.xz | tar -C root -xJ --keep-directory-symlink --no-same-owner
done
of base > root/packages/base
of more > root/packages/more
for package in $(of base) $(of more); do ln "packages/$package" root/packages/; done
install -m 755 "$from/init" root/init
(cd root && find . | cpio --quiet -o -H newc --owner=0:0) > initramfs.cpio
rm -rf kernel root
ls -l Image initramfs.cpio
