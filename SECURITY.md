# Security policy

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub:
[Report a vulnerability](https://github.com/kelsayed17/fnquant/security/advisories/new). Do not open a public issue.

Include what you found, how to reproduce it, and the impact you expect. You will get an acknowledgement within a week,
and a fix or a plan within 30 days for a confirmed issue.

## Supported versions

fnquant is pre-1.0: only the latest release receives fixes.

## Scope

fnquant is a native extension that reads the arrays and numbers its caller passes, so these are in scope:

- a crash, out-of-bounds access or memory corruption reachable from Python through a public function, stream or graph
  node;
- a Rust panic that reaches Python as anything but `fnquant.KernelPanic`, or that aborts the interpreter;
- an input (a length, a parameter, a setting) that makes fnquant read or write outside the arrays it was given or
  allocated.

The process ending when memory runs out is not in scope: a failed allocation aborts, as the README's Known limits say.
An output that differs from TA-Lib's Rust crate is a bug, not a vulnerability: please open an issue. A difference from
Python ta-lib alone is expected in some functions (see the README's Correctness section).
