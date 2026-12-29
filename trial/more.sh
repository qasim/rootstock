#!/bin/bash
# more.sh BEFORE AFTER: OpenSSL's own speeds and four loops of JavaScript in Debian's system, on two monitors by turns
set -e; scripts/debian/build.sh debian > /dev/null; rm -rf root; mkdir -p root/{proc,sys,dev,tmp,usr/{bin,sbin,lib}}; ln -s usr/bin usr/sbin usr/lib root/
for p in $(sed -n 's|^base .*/||p' scripts/debian/packages); do ar p "debian/packages/$p" data.tar.xz | tar -C root -xJ --keep-directory-symlink --no-same-owner; done
curl -fsSL --retry 5 -o o.deb "https://snapshot.debian.org/archive/debian/20261228T000000Z/pool/main/o/openssl/openssl_3.5.9-1~deb13u1_arm64.deb"; ar p o.deb data.tar.xz | tar -C root -xJ --keep-directory-symlink --no-same-owner
curl -fsSL --retry 5 -o bun.zip https://github.com/oven-sh/bun/releases/download/bun-v1.5.0/bun-linux-aarch64.zip; unzip -q -o bun.zip; cp bun-linux-aarch64/bun root/usr/bin/; cp trial/frint.js root/
cat > root/init <<'I'
#!/bin/sh
export PATH=/usr/sbin:/usr/bin HOME=/tmp LC_ALL=C; mount -t proc proc /proc; mount -t sysfs sys /sys; mount -t devtmpfs dev /dev; mount -t tmpfs tmp /tmp
for k in floor small chain round; do bun /frint.js $k 3000000 2>&1; done
openssl speed -seconds 2 rsa2048 ecdsap256 ecdhx25519 2>/dev/null | grep -v "^$\|options\|compiler\|version\|built\|CPUINFO"
openssl speed -seconds 2 -evp chacha20-poly1305 2>/dev/null | tail -1
echo o > /proc/sysrq-trigger; sleep 60
I
chmod 755 root/init; (cd root; find . | cpio --quiet -o -H newc --owner=0:0) > more.cpio
for turn in 1 2 3; do for m in "$@"; do echo "== $turn $m"; ROOTSTOCK_MONITOR=$m timeout 400 target/release/examples/linux debian/Image more.cpio --cpus 2 --memory 3072 --append "console=ttyAMA0 rdinit=/init panic=-1 quiet" < /dev/null | grep -av "^monitor" | tail -40; done; done
