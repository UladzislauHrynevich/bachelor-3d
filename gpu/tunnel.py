"""SK: Tunely medzi GPU notebookom (Kaggle/Colab) a počítačom používateľa. Iba štandardná knižnica.

1. QuickTunnel: notebook → internet cez Cloudflare quick tunnel (bez účtu). Beží v notebooku, nie doma:
   cloudflared potrebuje odchádzajúci port 7844, ktorý domáca alebo školská sieť môže blokovať.
2. BackendRelay: backend doma → worker v notebooku. Domáci počítač sa sám pripojí na adresu notebooku
   cez HTTPS (port 443, WebSocket, program chisel) a sprístupní mu svoj backend. Backend nie je verejný,
   doma netreba cloudflared a neplatí limit 100 MB na požiadavku. Domáca strana: scripts/connect_gpu.py.

EN: Tunnels between a GPU notebook (Kaggle/Colab) and the user's computer. Standard library only.

1. QuickTunnel: notebook → internet through a Cloudflare quick tunnel (no account). It runs in the notebook, not at
   home: cloudflared needs the outgoing port 7844, which a home or school network may block.
2. BackendRelay: backend at home → worker in the notebook. The home computer connects to the address of the notebook
   by itself over HTTPS (port 443, WebSocket, the program chisel) and gives it access to its backend. The backend is
   not public, no cloudflared is needed at home and the limit of 100 MB per request does not apply.
   Home side: scripts/connect_gpu.py.
"""
import gzip
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

CHISEL_VERSION = "1.12.0"
CHISEL_URL = f"https://github.com/jpillora/chisel/releases/download/v{CHISEL_VERSION}"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download"
TUNNEL_RE = re.compile(r"https://[a-z0-9]+(?:-[a-z0-9]+)+\.trycloudflare\.com")


class TunnelError(RuntimeError):
    pass


# ---------- programy / programs ----------

def _arch():
    machine = platform.machine().lower()
    arch = {"x86_64": "amd64", "amd64": "amd64", "aarch64": "arm64", "arm64": "arm64"}.get(machine)
    if sys.platform != "linux" or arch is None:
        raise TunnelError(f"automatické stiahnutie podporuje iba Linux amd64/arm64, nie {sys.platform}/{machine}")
    return arch


def _cache_dir():
    path = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "bachelor3d"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(url):
    with urlopen(Request(url, headers={"User-Agent": "bachelor-3d"}), timeout=120) as response:
        return response.read()


def _install(path, data):
    # SK: najprv vedľa a potom premenovať: prerušené sťahovanie nenechá polovičný program
    # EN: first next to it, then rename: an interrupted download does not leave half a program behind
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    tmp.write_bytes(data)
    tmp.chmod(0o755)
    tmp.replace(path)
    return str(path)


def cloudflared_binary():
    found = shutil.which("cloudflared")
    path = _cache_dir() / "cloudflared"
    if found or path.is_file():
        return found or str(path)
    return _install(path, _download(f"{CLOUDFLARED_URL}/cloudflared-linux-{_arch()}"))


def chisel_binary():
    found = shutil.which("chisel")
    path = _cache_dir() / f"chisel-{CHISEL_VERSION}"
    if found or path.is_file():
        return found or str(path)
    name = f"chisel_{CHISEL_VERSION}_linux_{_arch()}.gz"
    archive = _download(f"{CHISEL_URL}/{name}")
    sums = _download(f"{CHISEL_URL}/chisel_{CHISEL_VERSION}_checksums.txt").decode()
    expected = {line.split()[1]: line.split()[0] for line in sums.splitlines() if len(line.split()) == 2}
    if hashlib.sha256(archive).hexdigest() != expected.get(name):
        raise TunnelError(f"{name}: kontrolný súčet nesedí")
    return _install(path, gzip.decompress(archive))


# ---------- Cloudflare quick tunnel ----------

def _published(url):
    """SK: Pozná už verejné DNS adresu? Pýtame sa cez HTTPS, aby si miestny resolver nezapamätal „neexistuje“.

    EN: Does public DNS know the address yet? We ask over HTTPS so that the local resolver does not cache "does not
    exist".
    """
    host = url.split("://", 1)[1]
    request = Request(f"https://cloudflare-dns.com/dns-query?name={host}&type=A", headers={"Accept": "application/dns-json"})
    try:
        with urlopen(request, timeout=10) as response:
            return bool(json.load(response).get("Answer"))
    except (OSError, ValueError):
        # SK: DoH nedostupné: rozhodne priamy pokus v _reachable()
        # EN: DoH not available: the direct attempt in _reachable() decides
        return True


def _reachable(url):
    """SK: Odpovedá cez tunel náš server? Aj 4xx je odpoveď; 5xx vracia Cloudflare, keď tunel ešte nestojí.

    EN: Does our server answer through the tunnel? 4xx is an answer too; Cloudflare returns 5xx while the tunnel is not
    up yet.
    """
    try:
        with urlopen(Request(url, headers={"User-Agent": "bachelor-3d"}), timeout=10):
            return True
    except HTTPError as error:
        return error.code < 500
    except OSError:
        return False


# SK: HTTP/2 prvé: cez QUIC (predvolené v cloudflared) tiekli z Colabu do SR snímky len asi 115 kB/s,
# snímka 1280×720 (135 kB) prišla za 1,4 s namiesto 0,35 s. Merané 24. 12. 2026, pozri docs/viewer.md.
# EN: HTTP/2 first: over QUIC (the cloudflared default) frames from Colab to Slovakia came at only about 115 kB/s; a
# 1280×720 frame (135 kB) took 1.4 s instead of 0.35 s. Measured on 24.12.2026, see docs/viewer.md.
PROTOCOLS = ("http2", "quic")


class QuickTunnel:
    """SK: start() vráti adresu až vtedy, keď naozaj funguje zvonku; watch() tunel po výpadku obnoví.

    EN: start() returns the address only when it really works from outside; watch() restores the tunnel after an outage.
    """

    def __init__(self, port, check_path="/", attempts=4, ready_timeout=120):
        self.port, self.check_path = port, check_path
        self.attempts, self.ready_timeout = attempts, ready_timeout
        self.url, self.proc, self.log = None, None, []
        self.stopped = False

    def _read(self, proc, log):
        # SK: čítať stále, inak sa rúra zaplní a cloudflared zastane
        # EN: keep reading, otherwise the pipe fills up and cloudflared stops
        for line in proc.stderr:
            log.append(line.rstrip())
            del log[:-200]

    def _launch(self, protocol=PROTOCOLS[0]):
        # SK: každý pokus má vlastný log, aby sa nenašla adresa z predchádzajúceho
        # EN: each attempt has its own log, so that the address of the previous one is not found
        self.log = log = []
        self.proc = subprocess.Popen(
            [cloudflared_binary(), "tunnel", "--no-autoupdate", "--protocol", protocol,
             "--url", f"http://127.0.0.1:{self.port}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        threading.Thread(target=self._read, args=(self.proc, log), daemon=True).start()

    def _wait_ready(self):
        deadline = time.monotonic() + self.ready_timeout
        url = None
        while time.monotonic() < deadline:
            if url is None:
                url = next((m.group(0) for line in list(self.log) if (m := TUNNEL_RE.search(line))), None)
            if url and _published(url) and _reachable(url + self.check_path):
                return url
            if self.proc.poll() is not None:
                time.sleep(0.2)  # nechať dočítať posledné riadky / let it read the last lines
                return None
            time.sleep(2)
        return None

    def _reason(self):
        text = "\n".join(self.log)
        if re.search(r"status(?: code)?:? 429|429 Too Many", text):
            return "Cloudflare dočasne obmedzil vytváranie tunelov (429)"
        if "blocked or unreachable" in text or "failed to dial" in text.lower():
            return "sieť blokuje odchádzajúci port 7844"
        if self.proc.poll() is not None:
            return f"cloudflared skončil s kódom {self.proc.returncode}"
        return "adresa sa neotvorila v časovom limite"

    def start(self):
        reason = ""
        for attempt in range(1, self.attempts + 1):
            self._launch(PROTOCOLS[(attempt - 1) % len(PROTOCOLS)])
            self.url = self._wait_ready()
            if self.url:
                return self.url
            reason = self._reason()
            tail = "\n    ".join(self.log[-5:])
            self._kill()
            print(f"tunel, pokus {attempt}/{self.attempts}: {reason}\n    {tail}", flush=True)
            if attempt < self.attempts:
                # SK: pri 429 pomáha iba čakať, rýchle opakovanie obmedzenie predlžuje
                # EN: for 429 only waiting helps, quick retries make the limit last longer
                time.sleep(60 * attempt if "429" in reason else 5)
        raise TunnelError(f"tunel sa nepodarilo otvoriť: {reason}")

    def watch(self, on_new_url, interval=15):
        """SK: V pozadí: keď cloudflared skončí, otvorí nový tunel a oznámi novú adresu.

        EN: In the background: when cloudflared ends, opens a new tunnel and reports the new address.
        """
        def loop():
            while not self.stopped:
                time.sleep(interval)
                if self.stopped or (self.proc and self.proc.poll() is None):
                    continue
                print("tunel spadol, otváram nový…", flush=True)
                try:
                    on_new_url(self.start())
                except TunnelError as error:
                    print(error, flush=True)  # skúsi sa znova v ďalšom kole / tried again in the next round
        threading.Thread(target=loop, daemon=True).start()

    def stop(self):
        self.stopped = True
        self._kill()

    def _kill(self):
        proc, self.proc = self.proc, None
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(10)
            except subprocess.TimeoutExpired:
                proc.kill()


# ---------- backend doma → worker v notebooku / backend at home → worker in the notebook ----------

def parse_connect_link(link):
    """SK: 'https://adresa#meno:heslo' → (adresa, 'meno:heslo').

    EN: 'https://address#name:password' → (address, 'name:password').
    """
    url, _, auth = link.strip().partition("#")
    if not re.match(r"https?://[^/\s]+/?$", url) or not re.fullmatch(r"[\w-]+:[\w-]+", auth):
        raise ValueError("odkaz musí mať tvar https://….trycloudflare.com#meno:heslo")
    return url.rstrip("/"), auth


class BackendRelay:
    """SK: Strana notebooku: čaká na domáci počítač, jeho backend sprístupní na http://127.0.0.1:<backend_port>.

    EN: Notebook side: waits for the home computer and makes its backend available at http://127.0.0.1:<backend_port>.
    """

    def __init__(self, port=8790, backend_port=8791):
        self.port, self.backend_port = port, backend_port
        self.auth = f"worker:{secrets.token_urlsafe(24)}"
        self.backend_url = f"http://127.0.0.1:{backend_port}"
        self.proc, self.tunnel, self.authfile = None, None, None

    def start_server(self):
        # SK: klient smie otvoriť iba tento jeden port, nič iné v notebooku
        # EN: the client may open only this one port, nothing else in the notebook
        fd, self.authfile = tempfile.mkstemp(suffix=".json")
        with os.fdopen(fd, "w") as file:
            json.dump({self.auth: [rf"^R:127\.0\.0\.1:{self.backend_port}$"]}, file)
        self.proc = subprocess.Popen(
            [chisel_binary(), "server", "--host", "127.0.0.1", "--port", str(self.port),
             "--reverse", "--authfile", self.authfile],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def start(self, on_link):
        self.start_server()
        self.tunnel = QuickTunnel(self.port)
        on_link(f"{self.tunnel.start()}#{self.auth}")
        self.tunnel.watch(lambda url: on_link(f"{url}#{self.auth}"))

    def connected(self):
        return _reachable(self.backend_url + "/openapi.json")

    def wait(self, poll=3):
        while not self.connected():
            if self.proc.poll() is not None:
                raise TunnelError(f"chisel server skončil s kódom {self.proc.returncode}")
            time.sleep(poll)

    def stop(self):
        if self.tunnel:
            self.tunnel.stop()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            self.proc.wait(10)
        if self.authfile:
            Path(self.authfile).unlink(missing_ok=True)


def client_command(link, backend_port, relay_backend_port=8791):
    """SK: Strana domáceho počítača: (príkaz, prostredie). Heslo ide cez AUTH, aby ho nebolo vidieť v zozname procesov.

    EN: Home computer side: (command, environment). The password goes through AUTH so that the process list does not
    show it.
    """
    url, auth = parse_connect_link(link)
    command = [chisel_binary(), "client", "--keepalive", "20s", "--max-retry-interval", "15s",
               url, f"R:127.0.0.1:{relay_backend_port}:127.0.0.1:{backend_port}"]
    return command, {**os.environ, "AUTH": auth}
