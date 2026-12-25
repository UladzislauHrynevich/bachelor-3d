"""SK: Spojenie s GPU notebookom, spustené z webovej stránky namiesto druhého terminálu.

To isté robí scripts/connect_gpu.py: program chisel sa z tohto počítača pripojí na adresu notebooku a sprístupní mu
backend. Tu beží ako podproces backendu a jeho výstup určuje stav spojenia.

EN: Connection to the GPU notebook, started from the web page instead of a second terminal.

scripts/connect_gpu.py does the same: the program chisel connects from this computer to the address of the notebook and
gives it access to the backend. Here it runs as a subprocess of the backend and its output sets the connection state.
"""
import subprocess
import threading

from gpu.tunnel import client_command


class GpuConnection:
    def __init__(self):
        self.state, self.error, self._process = "disconnected", None, None
        self._lock = threading.Lock()

    def connect(self, link: str, port: int) -> None:
        # SK: prvé pripojenie stiahne chisel, preto sa príkaz pripraví pred ukončením starého spojenia
        # EN: the first connection downloads chisel, so the command is prepared before the old connection ends
        command, env = client_command(link, port)
        with self._lock:
            self._stop()
            self.state, self.error = "connecting", None
            self._process = subprocess.Popen(
                command, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE, text=True, errors="replace")
            threading.Thread(target=self._read, args=(self._process,), daemon=True).start()

    def disconnect(self) -> None:
        with self._lock:
            self._stop()
            self.state, self.error = "disconnected", None

    def _stop(self) -> None:
        process, self._process = self._process, None
        if process and process.poll() is None:
            process.terminate()
            try:
                process.wait(5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

    def _read(self, process) -> None:
        last = ""
        for line in process.stderr:
            last = line.strip() or last
            with self._lock:
                if self._process is not process:
                    continue  # nahradené novším spojením / replaced by a newer connection
                if "client: Connected" in line:
                    self.state, self.error = "connected", None
                elif "client: Disconnected" in line or "client: Retrying" in line:
                    self.state = "connecting"
                elif "client: Connection error" in line:
                    self.state, self.error = "connecting", last
        process.stderr.close()
        process.wait()
        with self._lock:
            if self._process is process:
                self._process, self.state, self.error = None, "disconnected", last or "The connection ended"


connection = GpuConnection()
