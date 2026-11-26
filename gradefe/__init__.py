"""Planning with expected free energy in learned world models: the F_EFE agent (gradefe.efe), the baselines
(gradefe.baselines) and the paper's experiments (gradefe.experiments).

Precision: float32 by default, the precision of the paper runs. Set GRADEFE_X64=1 before the first import to run
in float64 (the unit tests do).
"""
import os

# One XLA CPU thread pool per process (NPROC is read when the CPU client starts). The agent's kernels are
# small, so extra intra-op threads do not help one process and slow down parallel ones. Override by setting NPROC
# before the import.
os.environ.setdefault("NPROC", "1")

import jax  # noqa: E402

jax.config.update("jax_enable_x64", os.environ.get("GRADEFE_X64", "0") == "1")

# Persistent XLA compilation cache: compiled programs are reused by later processes with
# the same program, jax version and flags. Directory <repo>/.jax_cache (gitignored), or
# GRADEFE_JAX_CACHE=<dir>; GRADEFE_JAX_CACHE=0 disables it.
_cache = os.environ.get("GRADEFE_JAX_CACHE",
                        os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".jax_cache"))
if _cache not in ("0", "", "off"):
    jax.config.update("jax_compilation_cache_dir", _cache)
    # cache every program: the many small ones dominate the tests' JIT time.
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
