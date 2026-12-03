"""Which vehicle a question is about, so the manual search can stay inside that vehicle's manuals.

The knowledge base holds sections from ~70 manuals (one `source` per PDF, e.g.
"Bajaj_Dominar_400_Manual.pdf"). Without a filter, "how do I change the Dominar's engine oil"
can return an oil section from another vehicle's manual. Questions name vehicles in Latin
letters ("bajaj") or in Telugu script ("డొమినర్"), so Telugu words are transliterated to
Latin letters and compared loosely with the words in the manual names.
"""
import os
import re
from difflib import SequenceMatcher

# ── Telugu -> Latin letters (rough, phonetic; enough to compare with English names) ──
_VOWELS = {"అ": "a", "ఆ": "a", "ఇ": "i", "ఈ": "i", "ఉ": "u", "ఊ": "u", "ఋ": "ru", "ఎ": "e", "ఏ": "e",
           "ఐ": "ai", "ఒ": "o", "ఓ": "o", "ఔ": "au"}
_SIGNS = {"ా": "a", "ి": "i", "ీ": "i", "ు": "u", "ూ": "u", "ృ": "ru", "ె": "e", "ే": "e", "ై": "ai",
          "ొ": "o", "ో": "o", "ౌ": "au"}
_CONSONANTS = {"క": "k", "ఖ": "k", "గ": "g", "ఘ": "g", "ఙ": "n", "చ": "ch", "ఛ": "ch", "జ": "j", "ఝ": "j",
               "ఞ": "n", "ట": "t", "ఠ": "t", "డ": "d", "ఢ": "d", "ణ": "n", "త": "t", "థ": "t", "ద": "d",
               "ధ": "d", "న": "n", "ప": "p", "ఫ": "f", "బ": "b", "భ": "b", "మ": "m", "య": "y", "ర": "r",
               "ఱ": "r", "ల": "l", "ళ": "l", "వ": "v", "శ": "s", "ష": "sh", "స": "s", "హ": "h"}
_VIRAMA, _ANUSVARA = "్", "ం"


def transliterate(word):
    out, i = [], 0
    while i < len(word):
        ch = word[i]
        if ch in _CONSONANTS:
            out.append(_CONSONANTS[ch])
            nxt = word[i + 1] if i + 1 < len(word) else ""
            if nxt in _SIGNS:
                out.append(_SIGNS[nxt]); i += 1
            elif nxt == _VIRAMA:
                i += 1
            else:
                out.append("a")      # the inherent vowel
        elif ch in _VOWELS:
            out.append(_VOWELS[ch])
        elif ch == _ANUSVARA:
            out.append("n")
        elif ch.isascii():
            out.append(ch.lower())
        i += 1
    return "".join(out)


def _sound(word):
    """Spelling-insensitive form, so 'nexon', 'neksan' (నెక్సన్) and 'yaktiva' (యాక్టివా, Activa) compare well."""
    w = word.lower().replace("x", "ks").replace("ph", "f").replace("w", "v").replace("q", "k")
    w = re.sub(r"c(?=[eiy])", "s", w).replace("c", "k").replace("z", "j")
    w = re.sub(r"^ya(?=[^aeiou])", "a", w)          # Telugu writes a leading English "a" as యా
    return re.sub(r"(.)\1+", r"\1", w)              # repeated letters


# Words in manual names that do not identify a vehicle.
_GENERIC = {"manual", "manuals", "pdf", "brochure", "owner", "owners", "english", "assamese", "audio",
            "bs6", "v2", "old", "new", "basic", "conn", "nonconn", "connected", "tft", "the", "and", "smartplay",
            "pro", "plus", "natsa", "natsapdf", "am", "edge", "fi", "cng", "ev", "super", "non", "smart",
            "74e", "74w"}
# Model names that are also everyday words: these must match exactly, never loosely.
_EXACT_ONLY = {"star", "city", "sport", "tour", "model", "ray", "alto", "duke", "eeco"}
BRANDS = {"bajaj", "hero", "tvs", "honda", "hyundai", "ktm", "maruti", "suzuki", "royalenfield", "royal",
          "enfield", "tata", "tesla", "yamaha"}


def _name_words(source):
    """Identifying words of a manual name: 'TVS_ApacheRR310_Manual.pdf' -> ['apache', 'rr', '310']."""
    name = os.path.splitext(os.path.basename(source))[0]
    name = re.sub(r"pdf$", "", name, flags=re.I)
    if not re.search(r"\d{5}", name):              # leave part numbers like 99011M66T10 whole
        name = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", name)
    words = re.split(r"[^a-z0-9]+", name.lower())
    keep = []
    for w in words:
        if not w or w in _GENERIC:
            continue
        if re.search(r"\d", w) and re.search(r"[a-z]", w) and len(w) > 5:   # part numbers like 99011m66t10
            continue
        keep.append(w)
    return keep


class VehicleIndex:
    """Maps the words of every manual name to that manual's source."""

    def __init__(self, sources):
        self.models, self.brands, self.numbers = {}, {}, {}
        for src in sorted(set(sources)):
            for w in _name_words(src):
                if w.isdigit():
                    self.numbers.setdefault(w, set()).add(src)
                elif len(w) >= 3:
                    (self.brands if w in BRANDS else self.models).setdefault(w, set()).add(src)

    def sources_for(self, question, min_ratio=0.8):
        """The manuals a question names: by model if any model word matches, else by brand; else []."""
        words = [transliterate(w) for w in re.findall(r"[ఀ-౿]+|[A-Za-z][A-Za-z0-9]*", question)]
        words = [w for w in words if len(w) >= 3]

        def similar(w, name):
            if w == name:
                return True
            a, b = _sound(w), _sound(name)
            # Short names must match exactly; longer ones may differ a little, but start alike.
            return (name not in _EXACT_ONLY and len(a) >= 4 and len(b) >= 5 and a[0] == b[0]
                    and SequenceMatcher(None, a, b).ratio() >= min_ratio)

        def match(table):
            return {src for name, srcs in table.items() if any(similar(w, name) for w in words) for src in srcs}

        found = match(self.models) or match(self.brands)
        # A number in the question ("Pulsar 150", "Model 3") narrows to the manuals that carry it.
        for n in re.findall(r"\d+", question):
            narrowed = found & self.numbers.get(n, set())
            if narrowed:
                found = narrowed
        return sorted(found)
