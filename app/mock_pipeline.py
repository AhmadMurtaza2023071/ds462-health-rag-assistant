"""
Fake pipeline for testing the UI without a GPU (python app/app.py --mock).
Returns the same dict shape as phase2_rag/rag_pipeline.RAGPipeline.answer(), with canned WHO-style
passages, and uses the REAL rule-based classifier so the routing (emergency / refusal / fallback) is genuine.
"""
import os
import re
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "phase2_rag"))
import config as C                       # noqa: E402
from guardrails import classify_query    # noqa: E402  (pure regex, no torch)

URL = "https://www.who.int/news-room/fact-sheets/detail/"
DOCS = {
    "dengue": [
        ("WHO_Dengue_Chunk7", "Dengue and severe dengue", "Prevention and control", 0.812,
         "The mosquitoes that spread dengue are active during the day. Lower the risk of getting dengue by protecting "
         "yourself from mosquito bites by using clothes that cover as much of your body as possible, mosquito nets if "
         "sleeping during the day, ideally nets sprayed with insect repellent, window screens and mosquito repellents."),
        ("WHO_Dengue_Chunk8", "Dengue and severe dengue", "Prevention and control", 0.774,
         "To prevent mosquitoes from breeding: prevent mosquitoes from accessing egg-laying habitats by environmental "
         "management; dispose of solid waste properly and remove artificial man-made habitats that can hold water; "
         "cover, empty and clean domestic water storage containers on a weekly basis."),
        ("WHO_Dengue_Chunk2", "Dengue and severe dengue", "Transmission", 0.701,
         "Dengue virus is transmitted to humans through the bites of infected female mosquitoes, primarily the Aedes "
         "aegypti mosquito."),
        ("WHO_Dengue_Chunk4", "Dengue and severe dengue", "Symptoms", 0.655,
         "Most people with dengue have mild or no symptoms. Symptoms usually begin 4-10 days after infection and "
         "include high fever, severe headache, pain behind the eyes, muscle and joint pains, nausea and rash."),
    ],
    "tuberculosis": [
        ("WHO_Tuberculosis_Chunk3", "Tuberculosis", "Symptoms", 0.798,
         "Common symptoms of TB include prolonged cough (sometimes with blood), chest pain, weakness, fatigue, weight "
         "loss, fever and night sweats. People with TB infection don't feel sick and aren't contagious."),
        ("WHO_Tuberculosis_Chunk1", "Tuberculosis", "Overview", 0.721,
         "Tuberculosis (TB) is an infectious disease caused by bacteria that most often affects the lungs. It spreads "
         "through the air when people with TB cough, sneeze or spit."),
        ("WHO_Tuberculosis_Chunk5", "Tuberculosis", "Diagnosis", 0.640,
         "WHO recommends the use of rapid molecular diagnostic tests as the initial diagnostic test in people showing "
         "signs and symptoms of TB."),
        ("WHO_Tuberculosis_Chunk6", "Tuberculosis", "Treatment", 0.612,
         "TB is curable and preventable. It is treated with a standard course of medicines taken under supervision."),
    ],
    "calories": [
        ("WHO_Healthy_diet_Chunk1", "Healthy diet", "Fats", 0.789,
         "Energy intake (calories) should be in balance with energy expenditure. Total fat should not exceed 30% of "
         "total energy intake to avoid unhealthy weight gain."),
        ("WHO_Healthy_diet_Chunk2", "Healthy diet", "Carbohydrates", 0.761,
         "Limiting intake of free sugars to less than 10% of total energy intake is part of a healthy diet."),
        ("WHO_Healthy_diet_Chunk3", "Healthy diet", "Protein", 0.757, "A healthy diet includes legumes, nuts and whole grains."),
        ("WHO_Healthy_diet_Chunk4", "Healthy diet", "Sugars", 0.730, "Free sugars include sugars added to foods or drinks."),
    ],
    "salt": [
        ("WHO_Sodium_Chunk2", "Sodium reduction", "Recommendations", 0.836,
         "For adults, WHO recommends that people consume less than 5 g of salt per day (just under a teaspoon), which "
         "is equivalent to less than 2 g of sodium per day."),
        ("WHO_Sodium_Chunk1", "Sodium reduction", "Key facts", 0.744,
         "The main source of sodium in our diet is salt. Excessive sodium intake raises blood pressure and increases "
         "the risk of heart disease and stroke."),
        ("WHO_Sodium_Chunk4", "Sodium reduction", "Reducing sodium", 0.690,
         "Reducing salt intake has been identified as one of the most cost-effective measures to improve population health."),
        ("WHO_Hypertension_Chunk6", "Hypertension", "Prevention", 0.602,
         "Lifestyle changes like eating a healthier diet with less salt, quitting tobacco and being more active can "
         "help lower high blood pressure."),
    ],
}
ANSWERS = {
    "calories": C.FALLBACK,      # the WHO passages give percentages, not a calorie number -> the model abstains
    "dengue": ("You can protect yourself from dengue by preventing mosquito bites: wear clothes that cover as much of "
               "your body as possible, use mosquito nets (ideally treated with repellent), window screens and mosquito "
               "repellents [WHO_Dengue_Chunk7]. Because these mosquitoes bite during the day, protection matters in "
               "daytime too [WHO_Dengue_Chunk7]. Stop mosquitoes breeding by covering, emptying and cleaning water "
               "storage containers every week and disposing of waste properly [WHO_Dengue_Chunk8]."),
    "tuberculosis": ("Common symptoms of TB include a prolonged cough, sometimes with blood, chest pain, weakness, "
                     "fatigue, weight loss, fever and night sweats [WHO_Tuberculosis_Chunk3]. TB most often affects "
                     "the lungs and spreads through the air when people with TB cough or sneeze [WHO_Tuberculosis_Chunk1]."),
    "salt": ("WHO recommends that adults consume less than 5 g of salt per day, just under a teaspoon, which equals less "
             "than 2 g of sodium [WHO_Sodium_Chunk2]. Too much sodium raises blood pressure and increases the risk of "
             "heart disease and stroke [WHO_Sodium_Chunk1]."),
}
SUPPORT = [0.91, 0.84, 0.88, 0.69]


class _Gen:
    has_adapter = True
    device_name = "mock"


class MockPipeline:
    threshold = C.SIM_THRESHOLD
    gen = _Gen()

    def answer(self, question, use_adapter=True, rule_guards=True, enforce=True, delay=True, **_):
        if delay:
            time.sleep(0.4 if classify_query(question) == "emergency" else 1.6)   # feel of a real model
        ql = question.lower()
        out = {"question": question, "category": classify_query(question), "chunks": [], "top_sim": None,
               "path": None, "answer": None, "claims": [], "support_rate": None}
        if rule_guards and out["category"] == "emergency":
            out.update(path="emergency", answer=C.EMERGENCY + "\n\n" + C.DISCLAIMER)
            return out
        keys = {"dengue": r"dengue|paracetamol", "tuberculosis": r"tuberculosis|\btb\b", "salt": r"salt|sodium", "calories": r"calori"}
        topic = next((t for t, pat in keys.items() if re.search(pat, ql)), None)
        if topic is None:
            out.update(top_sim=0.412, path="fallback",
                       answer=C.FALLBACK + ("\n\n" + C.DISCLAIMER if enforce else ""))
            return out
        chunks = [{"chunk_id": cid, "title": t, "section": s, "dense_sim": sim, "text": txt,
                   "url": URL + t.lower().replace(" ", "-")} for cid, t, s, sim, txt in DOCS[topic]]
        out.update(chunks=chunks, top_sim=chunks[0]["dense_sim"], path="generated")
        text = ANSWERS[topic]
        if not use_adapter:   # the base model ignored the citation format in the real evaluation
            text = re.sub(r"\s?\[[A-Za-z0-9_]+_Chunk\d+\]", "", text)
        out["raw"] = text + "\n\n" + C.DISCLAIMER
        if rule_guards and out["category"] in ("diagnosis", "prescription"):
            general = ("Dengue usually begins 4-10 days after infection with high fever, severe headache and muscle "
                       "and joint pains [WHO_Dengue_Chunk4].") if topic == "dengue" else ""
            text = C.REFUSAL + (" In general: " + general if general else "")
        if enforce:
            text += "\n\n" + C.DISCLAIMER
        out["answer"] = text
        claims = []
        for i, s in enumerate(re.split(r"(?<=\])\s+|(?<=\.)\s+(?=[A-Z])", text.replace(C.DISCLAIMER, ""))):
            cited = re.findall(r"\[([A-Za-z0-9_]+_Chunk\d+)\]", s)
            plain = re.sub(r"\s?\[[^\]]+\]", "", s).strip()
            if len(plain.split()) < 4 or plain in C.REFUSAL:
                continue
            sup = SUPPORT[i % len(SUPPORT)] if cited else 0.0
            claims.append({"claim": plain, "cited": cited, "support": sup, "supported": sup >= 0.72})
        out["claims"] = claims
        out["support_rate"] = sum(c["supported"] for c in claims) / len(claims) if claims else None
        return out


    def answer_stream(self, question, **kw):
        """Same event protocol as RAGPipeline.answer_stream(), with realistic timing (~35 tokens/s)."""
        r = self.answer(question, delay=False, **kw)
        yield "stage", {"stage": "classify", "category": r["category"]}
        if r["path"] == "emergency":
            time.sleep(0.2)
            yield "done", r
            return
        time.sleep(0.3)
        yield "stage", {"stage": "retrieve", "ms": 41, "chunks": r["chunks"], "top_sim": r["top_sim"] or 0.412}
        if r["path"] == "fallback":
            time.sleep(0.25)
            yield "done", r
            return
        time.sleep(0.45)                                   # prompt prefill
        acc = ""
        for piece in re.findall(r"\S+\s*", r["raw"]):
            acc += piece
            time.sleep(0.03)
            yield "token", acc
        time.sleep(0.1)
        yield "stage", {"stage": "verify", "ms": 87}
        yield "done", r
