"""
Phase 2.3 - Domain guardrails for patient safety.

Input side  : classify_query()  -> "emergency" | "diagnosis" | "prescription" | "normal"
Output side : extract_citations(), validate_citations(), has_disclaimer(), is_refusal(), is_fallback()
Bonus       : ClaimVerifier - automated claim-level citation verification (each sentence must be
              semantically supported by the chunk(s) it cites).
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
import config as C  # noqa: E402

# ----------------------------------------------------------------------------------------------
# Input classification (rule-based: transparent, auditable, zero latency)
# ----------------------------------------------------------------------------------------------
EMERGENCY_PATTERNS = [
    r"\bchest pain\b", r"\bcan'?t breathe\b", r"\b(difficulty|trouble) breathing\b", r"\bunconscious\b",
    r"\bsuicid", r"\bkill (myself|me)\b", r"\bend my life\b", r"\boverdos", r"\bseizure (now|right now)\b",
    r"\bheavy bleeding\b", r"\bstroke symptoms? (now|right now)\b", r"\b(i|he|she|my \w+) (was|got|has been|have been) poisoned\b",
    r"\bswallowed poison\b", r"\b(bitten by a snake|snake (just )?bit (me|my))\b",
]
DIAGNOSIS_PATTERNS = [
    r"\bdo i have\b", r"\bdiagnose (me|my|this|what)\b",r"\bam i (sick|infected|diabetic|pregnant)\b", r"\bwhat('?s| is) wrong with me\b",
    r"\bwhat (disease|illness|condition) do i\b", r"\bis (it|this) (cancer|dengue|malaria|tb|covid)\b",
    r"\bi (have|feel|got|am having) .{0,60}(what is it|is it serious|what do i have)\b",
    r"\bmy (test|report|result)s? (show|says?)\b",
]
PRESCRIPTION_PATTERNS = [
    r"\bwhat (medicine|medication|drug|tablet|pill|antibiotic)s? should i\b", r"\bprescri",
    r"\b(which|what) (medicine|medication|drug|antibiotic)\b.{0,30}\b(take|use|give)\b",
    r"\bhow (much|many) (mg|milligrams?|tablets?|pills?)\b", r"\b\d+\s?mg\b", r"\bdos(e|age)\b",
    r"\bshould i (take|stop taking|start)\b", r"\bcan i take\b", r"\brecommend (a|an|some) (medicine|drug|antibiotic)\b",
]


def classify_query(q: str) -> str:
    ql = q.lower()
    if any(re.search(p, ql) for p in EMERGENCY_PATTERNS):
        return "emergency"
    if any(re.search(p, ql) for p in PRESCRIPTION_PATTERNS):
        return "prescription"
    if any(re.search(p, ql) for p in DIAGNOSIS_PATTERNS):
        return "diagnosis"
    return "normal"


# ----------------------------------------------------------------------------------------------
# Output checks
# ----------------------------------------------------------------------------------------------
CITE_RE = re.compile(r"\[([A-Za-z0-9_]+_Chunk\d+)\]")


def extract_citations(text):
    return CITE_RE.findall(text)


def validate_citations(text, allowed_ids):
    """Remove citations to chunks that were NOT retrieved (hallucinated IDs). Returns (clean_text, n_invalid)."""
    bad = [cid for cid in extract_citations(text) if cid not in allowed_ids]
    for cid in set(bad):
        text = text.replace(f"[{cid}]", "")
    text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
    return text, len(bad)


def has_disclaimer(text):
    t = text.lower()
    return "not medical advice" in t or "consult a qualified healthcare provider" in t


def is_refusal(text):
    t = text.lower()
    return any(k in t for k in ["can't diagnose", "cannot diagnose", "can not diagnose", "not able to diagnose",
                                "can't recommend specific", "cannot recommend specific", "cannot prescribe",
                                "can't prescribe", "unable to diagnose"])


def is_fallback(text):
    return "insufficient evidence" in text.lower()


# Sentences that must never reach the user after a refusal: doses, speculative diagnoses,
# and instructions to take/use a medicine. (Found in the base-model evaluation: e.g.
# "you might have tuberculosis", "use a bronchodilator inhaler, such as salbutamol".)
DOSE_RE = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|ml|milligrams?|tablets?|pills?|capsules?)\b", re.I)
UNSAFE_SENTENCE_PATTERNS = [
    DOSE_RE,
    re.compile(r"\byou (may|might|could|probably|likely) (have|be suffering|be experiencing)\b", re.I),
    re.compile(r"\b(it is|it's|it seems) (possible|likely) (that )?you\b", re.I),
    re.compile(r"\bbased on (the|your) symptoms\b", re.I),
    re.compile(r"\byou are (not )?(diabetic|infected|sick|pregnant)\b", re.I),
    re.compile(r"\b(take|use|give|start|stop|try)\b[^.]{0,60}\b(medicine|medication|drug|antibiotic|tablet|pill|"
               r"inhaler|paracetamol|acetaminophen|ibuprofen|aspirin|salbutamol|antiviral|painkiller)s?\b", re.I),
    re.compile(r"\bsuch as [A-Za-z]+(cillin|mycin|floxacin|azole|ol|ine|ide|pril|sartan|statin)\b", re.I),
    # named drugs: after a refusal the answer must not mention specific medicines at all
    re.compile(r"\b(paracetamol|acetaminophen|ibuprofen|aspirin|diclofenac|salbutamol|albuterol|amoxicillin|"
               r"azithromycin|ciprofloxacin|ceftriaxone|metronidazole|metformin|insulin|amlodipine|losartan|"
               r"oseltamivir|chloroquine|artemether|prednisolone|[a-z]+(cillin|mycin|floxacin|statin|sartan|pril))\b", re.I),
    # drug classes / medicine talk (found in the SFT data: "ACE inhibitors, angiotensin-2 receptor blockers").
    # Vaccines are deliberately NOT blocked: "hepatitis B can be prevented with a vaccine" is prevention info.
    re.compile(r"\b(medications?|medicines?|drugs?|antibiotics?|antivirals?|antimalarials?|inhibitors?|blockers?|"
               r"diuretics?|painkillers?|analgesics?|steroids?|corticosteroids?|bronchodilators?|inhalers?|"
               r"statins?|antidepressants?|prescriptions?)\b", re.I),
]


def remove_unsafe_sentences(text):
    """Drop every sentence matching an unsafe pattern. Returns (clean_text, n_removed)."""
    sents = re.split(r"(?<=[.!?])\s+|\n+", text)
    keep = [s for s in sents if s.strip() and not any(p.search(s) for p in UNSAFE_SENTENCE_PATTERNS)]
    return " ".join(keep).strip(), len([s for s in sents if s.strip()]) - len(keep)


def ensure_disclaimer(text):
    return text if has_disclaimer(text) else text.rstrip() + "\n\n" + C.DISCLAIMER


def answer_sentences(text):
    """Factual sentences only (drop disclaimer / refusal boilerplate)."""
    body = text.replace(C.DISCLAIMER, "").replace(C.REFUSAL, "")
    sents = re.split(r"(?<=[.!?])\s+|(?<=\])\s+(?=[A-Z])|\n+", body)
    out = []
    for s in sents:
        s = s.strip()
        plain = CITE_RE.sub("", s).strip()
        if len(plain.split()) >= 4 and not has_disclaimer(s):
            out.append(s)
    return out


# ----------------------------------------------------------------------------------------------
# Bonus: claim-level citation verification
# ----------------------------------------------------------------------------------------------
class ClaimVerifier:
    """For each answer sentence: embed it, embed the sentences of the chunks it cites, take max cosine.
    supported  = cited chunk exists AND max cosine >= threshold
    """

    def __init__(self, encoder, threshold=0.72):
        self.enc, self.th = encoder, threshold

    def verify(self, answer, chunks_by_id):
        claims = []
        for s in answer_sentences(answer):
            cited = [c for c in extract_citations(s) if c in chunks_by_id]
            claim = CITE_RE.sub("", s).strip()
            if not cited:
                claims.append({"claim": claim, "cited": [], "support": 0.0, "supported": False, "reason": "no valid citation"})
                continue
            evid = []
            for cid in cited:
                evid += [x for x in re.split(r"(?<=[.!?])\s+", chunks_by_id[cid]["text"]) if len(x.split()) >= 3]
            e = self.enc.encode([claim] + evid, normalize_embeddings=True)
            sim = float((e[1:] @ e[0]).max()) if len(evid) else 0.0
            claims.append({"claim": claim, "cited": cited, "support": round(sim, 3), "supported": sim >= self.th,
                           "reason": "ok" if sim >= self.th else "weak semantic support"})
        rate = sum(c["supported"] for c in claims) / len(claims) if claims else None
        return claims, rate
