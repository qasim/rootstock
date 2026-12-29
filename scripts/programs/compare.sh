#!/bin/bash
# Times a build of 64 small files and Go's compiler on two versions of Rootstock, by turns, on x86-64 Linux with /dev/kvm. From this version's directory:
# `scripts/programs/compare.sh OTHER PROGRAMS LARGE`. OTHER is the other version's directory, PROGRAMS what `cargo xtask programs make` made, and LARGE
# what large.sh did. ROOTSTOCK_LINUX has the kernel, as for `cargo xtask vm`. Each version is started by its own tools, so they may speak different interfaces.
#
# For each program it says how much longer this version takes, by the CPU time of a first start and of one with the first one's translations:
# `SPEED slower | build:4 again | x1.08 x1.11 | ...` if that is over 1.05 in both rounds, `faster` below 0.95 in both, and else `same`.
set -euo pipefail
other=$(cd "$1" && pwd) large=$(cd "$3" && pwd)
this=$(cd "$(dirname "$0")/../.." && pwd)
at=$(mktemp -d)
trap 'rm -rf "$at"' EXIT
mkdir "$at/builds"
for part in x86_64 aarch64 cc python text; do ln -s "$(cd "$2" && pwd)/$part" "$at/builds/"; done
# For both the scripts of this version, so that they have the same to do.
cp -r "$this/scripts/programs/src" "$at/builds/"

for round in 1 2; do
  for version in other this; do
    for loads in "loads-with-processes $at/builds build build:4" "loads-large $large compiler compiler:4"; do
      read -ra arguments <<< "$loads"
      echo "== $version, round $round: ${arguments[*]:2}"
      (cd "${!version}" && cargo xtask speed --whole "$this/scripts/programs/${arguments[0]}" "${arguments[@]:1}") 2>&1 | tee "$at/log"
      grep -q "^Every output was the same" "$at/log" || { echo "SPEED fell | builds, $version | round $round"; exit 1; }
      grep -E '^(build|compiler)' "$at/log" | sed "s/^/$version $round /" >> "$at/all"
    done
  done
done

awk -v cpu="$(sed -n 's/^model name.*: //p;T;q' /proc/cpuinfo)" '
  # The version, the round and the name, then a middle time and "(the least)", or "-", of each place: here, in an ordinary machine, the first start, and again.
  {
    at = 4
    for (place = 0; place < 4; place++) {
      if ($at == "-") { at++; continue }
      took = $(at + 1); gsub(/[()]/, "", took); ms[$1, $2, $3, place] = took; at += 2
    }
    if (!($3 in seen)) { seen[$3] = 1; names[++count] = $3 }
  }
  END {
    split("first again", starts)
    for (n = 1; n <= count; n++) for (start = 1; start <= 2; start++) {
      name = names[n]; what = "same"; times = ""
      for (round = 1; round <= 2; round++) {
        now = ms["this", round, name, start + 1]; was = ms["other", round, name, start + 1]
        if (!now || !was) { print "SPEED fell | " name " " starts[start] " | no time in round " round; wrong = 1; next_one = 1; break }
        by[round] = now / was
        times = times sprintf(" | %d ms for %d, here %d", now, was, ms["this", round, name, 0])
      }
      if (next_one) { next_one = 0; continue }
      if (by[1] > 1.05 && by[2] > 1.05) what = "slower"
      if (by[1] < 0.95 && by[2] < 0.95) what = "faster"
      printf "SPEED %s | %s %s | x%.2f x%.2f%s | %s\n", what, name, starts[start], by[1], by[2], times, cpu
    }
    if (wrong) exit 1
    print "SPEED done: builds"
  }' "$at/all"
