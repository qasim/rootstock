"use strict";
const [, , kind, times] = process.argv, n = +times;
const kinds = {
  floor(n) { let h = 0; for (let i = 0; i < n; i++) h = (h + Math.floor(1.8e12 + i / 3)) % 1e15; return h; },
  small(n) { let h = 0; for (let i = 0; i < n; i++) h = (h + Math.floor(1000 + i / 3)) % 1e15; return h; },
  chain(n) { let s = 1; for (let i = 0; i < n; i++) s = s * 16807 % 2147483647; return s; },
  round(n) { let h = 0; for (let i = 0; i < n; i++) h = (h + Math.round(1.8e12 + i / 3)) % 1e15; return h; },
};
kinds[kind](20000);
const at = performance.now(), answer = kinds[kind](n), took = performance.now() - at;
console.error(kind, "ns each", (took * 1e6 / n).toFixed(1));
console.log(kind, answer);
