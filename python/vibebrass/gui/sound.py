"""The sound of the editors: computed in another process, then played."""
from __future__ import annotations

import atexit
import multiprocessing
import os
import threading


class _Newer(Exception):
    """Another request came: this one is no longer wanted."""


def leave_with_parent():
    """A window that ends badly must not leave this process behind."""
    parent = multiprocessing.parent_process()
    if parent is not None:
        threading.Thread(target=lambda: (parent.join(), os._exit(1)), daemon=True).start()


def _work(pipe):
    """Compute the newest request received; the older ones are dropped, even begun."""
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")      # small matrices: threads only cost time
    from ..audition import Listener
    leave_with_parent()
    listener = Listener()

    def tell(text):
        if pipe.poll():
            raise _Newer
        pipe.send((number, None, None, text))

    while True:
        try:
            number, request = pipe.recv()
            while pipe.poll():
                number, request = pipe.recv()
        except (EOFError, OSError):
            return
        if request is None:
            continue
        try:
            answer = number, listener.render(request, tell), None, None
        except _Newer:
            continue
        except (BrokenPipeError, EOFError):
            return
        except Exception as error:                          # noqa: BLE001  shown to the person
            answer = number, None, str(error) or type(error).__name__, None
        try:
            pipe.send(answer)
        except (BrokenPipeError, OSError):
            return


class Worker:
    def __init__(self):
        self.number, self.process, self.pipe, self.news = 0, None, None, ""

    def start(self):
        self.close()                         # what is left of one that stopped by itself
        context = multiprocessing.get_context("spawn")
        self.pipe, other = context.Pipe()
        self.process = context.Process(target=_work, args=(other,), daemon=True)
        self.process.start()
        other.close()
        atexit.unregister(self.close)
        atexit.register(self.close)

    def ask(self, request):
        """Number of the request, given back with its answer."""
        if self.process is None or not self.process.is_alive():
            self.start()
        self.number, self.news = self.number + 1, ""
        self.pipe.send((self.number, request))
        return self.number

    def answer(self):
        """((sound, remark), error message) of the newest request, or None while it is computed: `news` then says where it is."""
        try:
            while self.pipe is not None and self.pipe.poll():
                number, sound, error, news = self.pipe.recv()
                if number == self.number and news is None:
                    return sound, error
                if number == self.number:
                    self.news = news
        except (EOFError, OSError):
            self.process = self.pipe = None
            return None, "the computation stopped unexpectedly: try again"
        return None

    def forget(self):
        """The answer of the request being computed is no longer wanted. The notes that were calibrated are kept."""
        self.number += 1
        try:
            if self.pipe is not None:
                self.pipe.send((self.number, None))
        except (BrokenPipeError, OSError):
            pass

    def close(self, wait=0.5):
        """An idle process leaves by itself; a busy one is stopped."""
        if self.pipe is not None:
            self.pipe.close()
        if self.process is not None and self.process.is_alive():
            self.process.join(wait)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(2)
        self.process, self.pipe = None, None


class Output:
    """The default audio device, through sounddevice."""

    def play(self, sound, fs=48000):
        """None, or why nothing is heard."""
        try:
            import sounddevice
        except (ImportError, OSError):
            return 'no audio output: install it with  pip install -e "python[gui]"'
        try:
            sounddevice.play(sound, fs)
        except Exception as error:                          # noqa: BLE001  PortAudio, device unplugged...
            return f"no audio output: {error}"
        return None

    def stop(self):
        try:
            import sounddevice
            sounddevice.stop()
        except Exception:                                   # noqa: BLE001  nothing was playing
            pass
