"""SK: Spoločná prehliadka scény: účastníci si cez server vymieňajú polohu kamery a jednu značku v scéne.

Každý účastník posiela POST /session s vlastným stavom asi 10× za sekundu a v odpovedi dostane stav ostatných.
Bežné krátke požiadavky namiesto WebSocketu: idú cez ten istý server a tunel ako snímky a nepotrebujú ďalšiu knižnicu.
Stav je iba v pamäti; kto sa 10 s neozve, zmizne aj so značkou.

Súradnice sú svet viewera bez vyrovnania horizontu (súbor otočený o 180° okolo X), aby si účastníci
s rôznym vyrovnaním rozumeli.

EN: Shared viewing of a scene: participants exchange the camera position and one marker in the scene through the server.

Each participant sends POST /session with their own state about 10× per second and gets the state of the others
back.
Ordinary short requests instead of a WebSocket: they use the same server and tunnel as the frames and need no other
library.
The state is only in memory; whoever is silent for 10 s disappears together with the marker.

The coordinates are the viewer world without horizon levelling (file rotated by 180° around X), so that
participants with different levelling understand each other.
"""
import json
import math
import threading
import time

# SK: karta na pozadí posiela iba raz za sekundu, preto rezerva
# EN: a background tab sends only once per second, hence the reserve
TIMEOUT = 10.0
MAX_PEOPLE = 8
MAX_NAME = 24


class SessionFull(Exception):
    pass


def _numbers(value, count):
    if (not isinstance(value, list) or len(value) != count
            or not all(type(v) in (int, float) and abs(v) <= 1e6 and math.isfinite(v) for v in value)):
        raise ValueError(f"očakáva sa {count} konečných čísel")
    return value


def parse_state(body: bytes):
    """Validácia vstupu z internetu, inak ValueError. / Validation of input from the internet, otherwise ValueError."""
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError("očakáva sa objekt")
    key, seq, name, token = data.get("id"), data.get("seq", 0), data.get("name", ""), data.get("token", "")
    if not isinstance(key, str) or not 8 <= len(key) <= 64:
        raise ValueError("id")
    if type(seq) is not int or not isinstance(name, str) or not isinstance(token, str):
        raise ValueError("seq, name alebo token")
    state = {"token": token, "id": key, "seq": seq, "leave": data.get("leave") is True}
    if not state["leave"]:
        marker = data.get("marker")
        state |= {
            "name": "".join(c for c in name if c.isprintable()).strip()[:MAX_NAME],
            "pos": _numbers(data.get("pos"), 3),
            "rot": _numbers(data.get("rot"), 4),
            "marker": None if marker is None else _numbers(marker, 3),
        }
    return state


class Session:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        # tajné id → stav; ostatným sa posiela iba číslo n / secret id → state; the others are sent only the number n
        self.people = {}
        # SK: id odídených → čas: požiadavka, ktorú odchod predbehol, ich nesmie vrátiť
        # EN: ids of those who left → time: a request overtaken by the leaving must not bring them back
        self.left = {}
        self.lock = threading.Lock()

    def update(self, state):
        """SK: Uloží stav účastníka a vráti, čo má vidieť.

        EN: Stores the state of a participant and returns what they should see.
        """
        with self.lock:
            now = self.clock()
            self.people = {k: p for k, p in self.people.items() if now - p["seen"] <= TIMEOUT}
            self.left = {k: t for k, t in self.left.items() if now - t <= TIMEOUT}
            key = state["id"]
            if state["leave"] and self.people.pop(key, None):
                self.left[key] = now
            if state["leave"] or key in self.left:
                return {"you": None, "people": []}
            me = self.people.get(key)
            if me is None:
                if len(self.people) >= MAX_PEOPLE:
                    raise SessionFull
                used = {p["n"] for p in self.people.values()}
                me = self.people[key] = {"n": min(set(range(1, MAX_PEOPLE + 1)) - used), "seq": -1}
            me["seen"] = now
            # staršia požiadavka mohla po sieti prísť neskôr / an older request may have arrived later over the network
            if state["seq"] > me["seq"]:
                me.update({k: state[k] for k in ("seq", "name", "pos", "rot", "marker")})
            others = [{k: p[k] for k in ("n", "name", "pos", "rot", "marker")}
                      for k_, p in self.people.items() if k_ != key]
            return {"you": me["n"], "people": sorted(others, key=lambda p: p["n"])}
