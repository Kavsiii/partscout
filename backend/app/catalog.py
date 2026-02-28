from dataclasses import dataclass
from hashlib import sha256
from json import dumps
from dataclasses import asdict

FAMILIES = {"NC-70": "NC", "DR-24": "DR", "HX-9": "HX"}
PARTS = {
    "housing": ("spring clip that holds the side panel", "rubber foot for the underside",
                "button cover for power", "rear shell latch"),
    "drive": ("flat belt for the drive pulley", "idler tyre for tape winding",
              "thrust washer for the motor shaft", "capstan flywheel"),
    "transport": ("spring for eject", "pinch roller for tape feed",
                  "head rail for azimuth adjustment", "stop lever for the cassette cradle"),
    "display": ("lamp for the tape counter", "bezel around the level meter",
                "counter reset button", "plastic window for the counter"),
    "power": ("clip for the battery lid", "contact spring for battery negative",
              "DC socket collar", "switch for external supply"),
    "audio": ("headphone jack gasket", "volume slider cap", "insulating pad for microphone",
              "speaker cone mounting ring"),
    "deck": ("hinge on the cassette door", "spring that returns the cassette door",
             "stud for the lid", "compression pad behind the tape"),
    "boards": ("washer under the circuit board", "standoff at the board corner",
               "short harness for control board", "white ribbon connector latch"),
    "mechanism": ("tension spring for the tension arm", "circlip for the spindle",
                  "take-up reel hub", "tape guide post"),
    "controls": ("pause lever for the front bar", "slider for playback mode",
                 "record interlock cam", "fast-forward button cap"),
}


@dataclass(frozen=True)
class Part:
    code: str
    aliases: tuple[str, ...]
    assembly: str
    description: str
    model: str
    successor: str | None = None

    @property
    def index_text(self):
        return f"{self.code} {' '.join(self.aliases)} {self.assembly} {self.description} {self.model}"


def catalog():
    rows = []
    for model, prefix in FAMILIES.items():
        for i, (assembly, items) in enumerate(PARTS.items()):
            for j, text in enumerate(items):
                code = f"{prefix}-{110 + i * 13 + j:03d}{'ABCD'[j]}"
                if i == j == 0 and model != "HX-9":
                    code = "CR-481B" if model == "NC-70" else "CR-418B"
                successor = f"{prefix}-{111 + i * 13:03d}B" if j == 0 and i >= 2 else None
                rows.append(Part(code, (code.replace("-", ""),), assembly, text, model, successor))
    return rows


def digest(parts):
    return sha256(dumps([asdict(p) for p in parts], sort_keys=True).encode()).hexdigest()
