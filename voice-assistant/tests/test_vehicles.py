"""Vehicle-aware manual search: questions naming a vehicle search that vehicle's manuals first."""
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
os.environ.setdefault("GEMINI_API_KEY", "test-key")

import pytest  # noqa: E402
import api  # noqa: E402
import vehicles  # noqa: E402

# A sample of the real manual file names in the knowledge base.
SOURCES = ["Bajaj_Dominar_400_Manual.pdf", "Bajaj_Pulsar_150_Manual.pdf", "Bajaj_Pulsar_NS200_Manual.pdf",
           "Tata_NexonEV_Manual.pdf", "Tata_Altroz_Manual.pdf", "Honda_Activa_Old_Manual.pdf",
           "Hyundai_Creta_Manual.pdf", "CELERIO_99011M81R09-74Wpdf.pdf", "TVS_Apache160_4V_Manual.pdf",
           "TVS_StarCity_Manual.pdf", "TVS_Jupiter125_Manual.pdf", "RoyalEnfield_Bullet350_Manual.pdf",
           "RoyalEnfield_Himalayan_Manual.pdf", "Tesla_Model3_Manual.pdf", "Tesla_ModelY_Manual.pdf",
           "New-Super-CARRY-English_Assamesepdf.pdf", "TVS_Radeon_Manual.pdf"]
INDEX = vehicles.VehicleIndex(SOURCES)


@pytest.mark.parametrize("telugu, latin", [("డొమినర్", "dominar"), ("పల్సర్", "palsar"), ("అపాచీ", "apachi"),
                                           ("బుల్లెట్", "bullet")])
def test_transliterates_telugu_vehicle_names(telugu, latin):
    assert vehicles.transliterate(telugu) == latin


@pytest.mark.parametrize("question, expected", [
    ("నాకు bajaj డొమినర్ ఇంజన్ ఆయిల్ ఎలా మార్చాలో చెప్పావా", ["Bajaj_Dominar_400_Manual.pdf"]),
    ("నాకు ఒక కారు ఉంది టాటా నెక్సన్ దానికి ఇంజన్ ఆయిల్", ["Tata_NexonEV_Manual.pdf"]),
    ("హోండా యాక్టివా టైర్ ప్రెజర్ ఎంత?", ["Honda_Activa_Old_Manual.pdf"]),
    ("పల్సర్ 150 సర్వీస్ ఎప్పుడు?", ["Bajaj_Pulsar_150_Manual.pdf"]),           # the number narrows it
    ("అపాచీ బైక్ చైన్", ["TVS_Apache160_4V_Manual.pdf"]),
    ("రాయల్ ఎన్‌ఫీల్డ్ బుల్లెట్ 350", ["RoyalEnfield_Bullet350_Manual.pdf"]),
    ("టెస్లా మోడల్ 3 ఛార్జింగ్", ["Tesla_Model3_Manual.pdf"]),
    ("జూపిటర్ స్కూటర్ బ్యాటరీ", ["TVS_Jupiter125_Manual.pdf"]),               # "scooter" is not "Star City"
    ("tvs star city chain", ["TVS_StarCity_Manual.pdf"]),
])
def test_finds_the_named_vehicle(question, expected):
    assert INDEX.sources_for(question) == expected


@pytest.mark.parametrize("question", ["ఇంజిన్ ఆయిల్ ఎప్పుడు మార్చాలి?", "హైదరాబాద్ ఏ రాష్ట్రానికి రాజధాని?",
                                      "నువ్వు ఎవరు?", "టైర్ ప్రెజర్ ఎంత ఉండాలి?"])
def test_no_vehicle_named_means_no_filter(question):
    assert INDEX.sources_for(question) == []


def test_brand_alone_searches_that_brands_manuals():
    assert INDEX.sources_for("బజాజ్ బైక్ ఆయిల్") == ["Bajaj_Dominar_400_Manual.pdf", "Bajaj_Pulsar_150_Manual.pdf",
                                                    "Bajaj_Pulsar_NS200_Manual.pdf"]


# ── Retrieval with the filter ────────────────────────────────────────────────
class Collection:
    """Sections per manual with a fixed distance; honours the `source $in` filter."""

    def __init__(self, sections):
        self.sections, self.wheres = sections, []

    def query(self, query_embeddings, n_results, where=None):
        self.wheres.append(where)
        allowed = set(where["source"]["$in"]) if where else None
        hits = sorted(s for s in self.sections if allowed is None or s[2] in allowed)[:n_results]
        return {"distances": [[h[0] for h in hits]], "documents": [[h[1] for h in hits]],
                "metadatas": [[{"source": h[2]} for h in hits]]}


@pytest.fixture
def kb(monkeypatch):
    def setup(sections):
        col = Collection(sections)
        monkeypatch.setattr(api, "_manuals_collection", col)
        monkeypatch.setattr(api, "_vehicle_index", vehicles.VehicleIndex(s[2] for s in sections))
        monkeypatch.setattr(api, "_embed_model", SimpleNamespace(encode=lambda t: SimpleNamespace(tolist=lambda: [[0.0]])))
        return col
    return setup


def test_named_vehicle_wins_over_a_closer_section_from_another_vehicle(kb, monkeypatch):
    monkeypatch.setattr(api, "gemini_translate", lambda *a: pytest.fail("no translation needed"))
    col = kb([(0.20, "Pulsar: change oil every 5,000 km", "Bajaj_Pulsar_150_Manual.pdf"),
              (0.30, "Dominar: change oil every 10,000 km", "Bajaj_Dominar_400_Manual.pdf")])
    ctx = api.retrieve_manual_context("డొమినర్ ఆయిల్ ఎప్పుడు మార్చాలి?")
    assert ctx == {"passage": "Dominar: change oil every 10,000 km", "source": "Bajaj_Dominar_400_Manual.pdf"}
    assert col.wheres[0] == {"source": {"$in": ["Bajaj_Dominar_400_Manual.pdf"]}}


def test_named_vehicle_accepts_a_slightly_weaker_match_from_its_own_manual(kb, monkeypatch):
    monkeypatch.setattr(api, "gemini_translate", lambda *a: pytest.fail("0.40 is close enough for the named vehicle"))
    kb([(0.40, "Dominar: oil every 10,000 km", "Bajaj_Dominar_400_Manual.pdf"),
        (0.30, "Pulsar: oil every 5,000 km", "Bajaj_Pulsar_150_Manual.pdf")])
    assert api.retrieve_manual_context("డొమినర్ ఆయిల్?")["source"] == "Bajaj_Dominar_400_Manual.pdf"


def test_never_answers_from_another_vehicles_manual(kb, monkeypatch):
    calls = []
    monkeypatch.setattr(api, "gemini_translate", lambda t, a, b: calls.append(t) or "dominar oil grade?")
    col = kb([(0.60, "Dominar: wiring diagram", "Bajaj_Dominar_400_Manual.pdf"),
              (0.25, "Creta: engine oil grades", "Hyundai_Creta_Manual.pdf")])
    assert api.retrieve_manual_context("డొమినర్ ఆయిల్ గ్రేడ్?") is None   # the Creta section is not used
    assert len(calls) == 1 and all(w is not None for w in col.wheres)


def test_question_without_a_vehicle_is_not_filtered(kb):
    col = kb([(0.20, "Oil capacity 3.5 L", "Tata_Altroz_Manual.pdf")])
    assert api.retrieve_manual_context("ఆయిల్ ఎంత?")["source"] == "Tata_Altroz_Manual.pdf"
    assert col.wheres == [None]
