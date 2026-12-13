"""Stamp one PDF outside the request process.

A native crash here exits this process only. The request then reports the
error, or retries with the white boxes painted on top and nothing rewritten.
"""
import json
import os
import signal
import sys


def _die_clean(signum, _frame):
    """Heap aborts and MuPDF faults must not arrive as SIGABRT.

    The server treats a signal death as a failed request and never gets to
    read the output or try another stamper.
    """
    os._exit(1 if signum else 1)


signal.signal(signal.SIGABRT, _die_clean)
try:
    signal.signal(signal.SIGSEGV, _die_clean)
except Exception:
    pass


def main() -> None:
    os.environ["PDF_STAMP_WORKER"] = "1"
    job = json.loads(sys.argv[1])
    if job.get("safe"):
        os.environ["PDF_SAFE_WHITEOUT"] = "1"
    sys.path.insert(0, job["api_dir"])
    from lib.redactor import process_pdf_bytes

    with open(job["src"], "rb") as handle:
        data = handle.read()
    out = process_pdf_bytes(
        data,
        job.get("path") or "",
        bool(job.get("footer", True)),
        job.get("whiteouts") or None,
        job.get("delete_pages") or None,
    )
    with open(job["dst"], "wb") as handle:
        handle.write(out)
        handle.flush()
        os.fsync(handle.fileno())
    # MuPDF teardown aborts on some pricing packages after a good write.
    # Exit without running destructors so the parent can keep the file.
    os._exit(0)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        sys.stderr.flush()
        os._exit(1)
