"""Local, extractive evidence retrieval: citations are grounded in supplied text."""
from __future__ import annotations
import re
from dataclasses import dataclass
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@dataclass(frozen=True)
class Source:
    title:str
    text:str

DEMO_SOURCES=[
    Source("Forecasting and leakage (demo note)",
           "A time-series forecast should use information available before its target time. Chronological validation helps avoid training on future observations. A persistence baseline predicts the next period using the most recent value. Mean absolute error measures the average absolute difference between predictions and observations."),
    Source("Air quality modelling (demo note)",
           "Environmental monitoring combines station observations and atmospheric reanalysis. Fine particulate matter, PM2.5, is an air pollution indicator. Spatial resolution and missing measurements affect how representative estimates are. Model associations do not by themselves establish causal relationships."),
    Source("Scientific evidence (demo note)",
           "A literature review should describe search criteria and assess source quality. Extractive research tools return evidence passages from the original documents. Citations should point to the supplied sources rather than invented publications. Independent verification is necessary before relying on a research summary."),
    Source("Machine learning evaluation (demo note)",
           "A holdout test set estimates performance on unseen examples. Validation data is used for choosing models and settings. Comparing with simple baselines helps demonstrate whether complexity creates value. Distribution shift can degrade model performance after deployment.")
]
def sentences(text:str)->list[str]:
    text=re.sub(r"\s+"," ",text).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+",text) if len(s.strip())>=12]

def parse_sources(text:str)->list[Source]:
    """One source per heading, marked by '## Title'."""
    blocks=re.split(r"(?m)^##\s+(.+?)\s*$",text)
    if not blocks or len(blocks)<3:
        raise ValueError("Use headings in the form '## Source title'.")
    if blocks[0].strip():
        raise ValueError("Start with a '## Source title' heading.")
    sources=[Source(blocks[i].strip(),blocks[i+1].strip()) for i in range(1,len(blocks),2)]
    if not sources or any(not s.text for s in sources):
        raise ValueError("Every source needs a title and text.")
    if len(sources)>40 or len(text)>100_000:
        raise ValueError("Limit: 40 sources and 100,000 characters.")
    return sources

class ResearchAgent:
    """Plan search, retrieve source passages, construct an extractive evidence brief."""
    def search(self,query:str,sources:list[Source],limit:int=6)->dict:
        query=query.strip()
        if not 3<=len(query)<=500:
            raise ValueError("Question must contain 3–500 characters.")
        if not sources or len(sources)>40 or sum(len(s.text) for s in sources)>100_000:
            raise ValueError("Provide 1–40 sources, at most 100,000 characters.")
        passages=[(idx+1,source.title,s) for idx,source in enumerate(sources) for s in sentences(source.text)]
        if not passages:
            raise ValueError("No searchable passages.")
        vectorizer=TfidfVectorizer(stop_words="english",ngram_range=(1,2),sublinear_tf=True)
        try:
            matrix=vectorizer.fit_transform([p[2] for p in passages])
            q=vectorizer.transform([query])
        except ValueError:
            raise ValueError("No usable search terms in documents.")
        scores=cosine_similarity(q,matrix).ravel()
        ranking=sorted(range(len(passages)),key=lambda i:(-scores[i],i))
        evidence=[]
        used=set()
        for i in ranking:
            if scores[i]<=0.04: break
            sid,title,quote=passages[i]
            if quote.casefold() in used: continue
            used.add(quote.casefold())
            evidence.append({"source_id":sid,"source_title":title,"quote":quote,"relevance":round(float(scores[i]),3)})
            if len(evidence)>=limit: break
        return {"question":query,"method":"TF-IDF cosine retrieval; exact source extracts, not generated claims",
                "status":"evidence_found" if evidence else "insufficient_evidence",
                "searched_sources":len(sources),"passages":len(passages),
                "steps":["Validate question and corpus","Index source sentences","Rank by query relevance","Return exact passages with source identifiers"],
                "evidence":evidence,
                "note":"Relevance is a similarity score, not evidence quality or factual accuracy. Verify source credibility."}
