"""Reproduce a mid-vectorize interruption of the knowledge-base CLI for the ch03 demo.

A full rebuild takes only seconds on the GPU, so a hand-timed Ctrl+C is unreliable. This helper runs the real
`app.knowledge.cli` with every embedding batch slowed to ~1.5 s and sends SIGINT to its own process after N seconds
(the in-process equivalent of Ctrl+C). Everything else is the shipped code.

Set KB_VECTORIZE_BATCH=2 so there are many small batches to interrupt between, and run from the repo root with
PYTHONPATH=. so `app` is importable:

    KB_VECTORIZE_BATCH=2 PYTHONPATH=. uv run python scripts/kb_interrupt_demo.py 25 rebuild --yes
    KB_VECTORIZE_BATCH=2 PYTHONPATH=. uv run python scripts/kb_interrupt_demo.py 20 vectorize

Arguments: SECONDS (delay before SIGINT; BGE-M3 load counts toward it) followed by the normal CLI arguments.
Exit code 130 means it was interrupted. Afterwards `make kb-status` shows pending > 0 and `make kb-vectorize` completes it.
"""
import signal
import sys
import threading
import time


def main(argv: list[str]) -> int:
    if len(argv) < 2 or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv and argv[0] in ("-h", "--help") else 2
    from app.knowledge import cli

    original = cli._LazyEmbedder.encode

    def slow(self, texts):
        time.sleep(1.5)
        return original(self, texts)

    cli._LazyEmbedder.encode = slow
    threading.Timer(float(argv[0]), lambda: signal.raise_signal(signal.SIGINT)).start()
    try:
        return cli.main(argv[1:])
    except KeyboardInterrupt:
        print("^C interrupted")
        return 130


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
