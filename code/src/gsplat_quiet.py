import contextlib
import os
import sys

DEFAULT_LOG = "output/gsplat_build.log"


@contextlib.contextmanager
def _redirect_fds(path):
    """Redirect file descriptors 1 and 2 to a log file for the block."""
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(path, "a") as log:
        sys.stdout.flush()
        sys.stderr.flush()
        old_stdout = os.dup(1)
        old_stderr = os.dup(2)
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(old_stdout, 1)
            os.dup2(old_stderr, 2)
            os.close(old_stdout)
            os.close(old_stderr)


def import_rasterization(log_path=None):
    """Import gsplat's rasterizer with its noisy JIT build output redirected.

    gsplat prints a rich progress spinner and compiler output while it builds
    its CUDA extension on first use. In Colab that can flood the notebook and
    crash the browser tab, so the output is written to a log file instead.
    Set ``GSPLAT_VERBOSE=1`` to keep the original behavior.
    """
    log_path = log_path or os.environ.get("GSPLAT_BUILD_LOG", DEFAULT_LOG)

    if os.environ.get("GSPLAT_VERBOSE", "0") == "1":
        from gsplat import rasterization

        return rasterization

    print("initializing gsplat (build logs -> %s)" % log_path)
    sys.stdout.flush()
    try:
        with _redirect_fds(log_path):
            from gsplat import rasterization
        return rasterization
    except Exception:
        print("gsplat failed to initialize; see %s for the build log" % log_path)
        raise
