#!/bin/bash
set -euo pipefail
# Edit module loads / MPI launcher / VASP binary for styx.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for d in "$ROOT"/*/; do
  [ -d "$d" ] || continue
  (cd "$d" && mpirun vasp_std > vasp.out)
done
