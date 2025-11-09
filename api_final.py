from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import pandas as pd, os, re, json   # ✅ Added json import
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# --------------------------------------------------
# ✅ Initialize FastAPI
# --------------------------------------------------
app = FastAPI(title="SHL Assessment Recommender - Final API")

# --------------------------------------------------
# ✅ Load catalog data safely
# --------------------------------------------------
CATALOG_CSV = os.path.join(os.path.dirname(__file__), "catalog_from_train_urls.csv")

if not os.path.exists(CATALOG_CSV):
    raise RuntimeError(f"Catalog CSV not found at {CATALOG_CSV}")

catalog_df = pd.read_csv(CATALOG_CSV)

# Ensure required columns exist
for c in ['url', 'name', 'description', 'duration', 'adaptive_support', 'remote_support', 'test_type']:
    if c not in catalog_df.columns:
        raise RuntimeError(f"Catalog missing column: {c}")

# Build TF-IDF vectors over name + description
catalog_df['__text__'] = catalog_df['name'].astype(str) + " . " + catalog_df['description'].astype(str)
vectorizer = TfidfVectorizer(stop_words='english', max_features=8000)
catalog_vecs = vectorizer.fit_transform(catalog_df['__text__'].tolist())

# --------------------------------------------------
# ✅ Pydantic Model for Request
# --------------------------------------------------
class RecommendRequest(BaseModel):
    query: str
    top_k: int = 6
    mode: Optional[str] = "balanced"  # options: 'tfidf' or 'balanced'

# --------------------------------------------------
# ✅ Helper Functions
# --------------------------------------------------
def classify_text_simple(t):
    """Classify catalog item text as technical, behavioral, or other"""
    t_low = str(t).lower()
    tech_kws = [
        'java', 'python', 'c++', 'coding', 'software', 'technical',
        'developer', 'programming', 'sql', 'javascript', 'numerical',
        'data', 'algorithm', 'excel'
    ]
    beh_kws = [
        'personality', 'opq', 'interpersonal', 'communication', 'behaviour',
        'behavior', 'motivation', 'leadership', 'teamwork', 'collaboration',
        'soft skill', 'sales'
    ]
    score = 0
    for kw in tech_kws:
        if kw in t_low:
            score += 1
    for kw in beh_kws:
        if kw in t_low:
            score -= 1
    if score > 0:
        return 'technical'
    if score < 0:
        return 'behavioral'
    return 'other'


def detect_query_domain(q):
    """Detect whether query is more technical or behavioral"""
    ql = q.lower()
    tech = any(kw in ql for kw in [
        'java', 'python', 'sql', 'javascript', 'developer', 'technical',
        'coding', 'programming', 'data', 'numerical', 'analyst', 'engineer', 'software'
    ])
    beh = any(kw in ql for kw in [
        'personality', 'behaviour', 'behavior', 'soft skill', 'communication',
        'collaboration', 'team', 'leadership', 'interpersonal', 'motivate',
        'motivation', 'sales'
    ])
    if tech and beh:
        return 'both'
    if tech:
        return 'technical'
    if beh:
        return 'behavioral'
    return 'both'

# --------------------------------------------------
# ✅ Health Endpoint
# --------------------------------------------------
@app.get("/health")
def health():
    return {"status": "ok", "catalog_size": len(catalog_df)}

# --------------------------------------------------
# ✅ Main Recommendation Endpoint
# --------------------------------------------------
@app.post("/recommend")
def recommend(req: RecommendRequest):
    q = req.query.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Empty query")

    top_k = max(1, min(10, int(req.top_k)))

    # Compute similarity
    q_vec = vectorizer.transform([q])
    sims = cosine_similarity(q_vec, catalog_vecs)[0]
    idx_sorted = np.argsort(sims)[::-1]

    mode = req.mode or "balanced"
    selected = []

    # TF-IDF mode (no balancing)
    if mode == 'tfidf':
        selected = idx_sorted[:top_k]

    # Balanced mode
    else:
        domain = detect_query_domain(q)
        if domain == 'both':
            tech_candidates = [
                idx for idx in idx_sorted
                if classify_text_simple(catalog_df.iloc[idx]['__text__']) == 'technical'
            ]
            beh_candidates = [
                idx for idx in idx_sorted
                if classify_text_simple(catalog_df.iloc[idx]['__text__']) == 'behavioral'
            ]
            t_need = top_k // 2
            b_need = top_k - t_need
            selected += tech_candidates[:t_need]
            selected += beh_candidates[:b_need]
            if len(selected) < top_k:
                for idx in idx_sorted:
                    if idx not in selected:
                        selected.append(idx)
                    if len(selected) >= top_k:
                        break

        elif domain == 'technical':
            selected = [
                idx for idx in idx_sorted
                if classify_text_simple(catalog_df.iloc[idx]['__text__']) == 'technical'
            ][:top_k]
            if len(selected) < top_k:
                for idx in idx_sorted:
                    if idx not in selected:
                        selected.append(idx)
                    if len(selected) >= top_k:
                        break

        else:  # behavioral
            selected = [
                idx for idx in idx_sorted
                if classify_text_simple(catalog_df.iloc[idx]['__text__']) == 'behavioral'
            ][:top_k]
            if len(selected) < top_k:
                for idx in idx_sorted:
                    if idx not in selected:
                        selected.append(idx)
                    if len(selected) >= top_k:
                        break

    # Build response
    # recommendations = []
    # for idx in selected[:top_k]:
    #     row = catalog_df.iloc[idx]
    #     recommendations.append({
    #         "url": row['url'],
    #         "name": row['name'],
    #         "adaptive_support": row.get('adaptive_support', 'No'),
    #         "description": row.get('description', ''),
    #         "duration": int(row.get('duration', 30)),
    #         "remote_support": row.get('remote_support', 'Yes'),
    #         "test_type": json.loads(row['test_type'])
    #         if isinstance(row.get('test_type'), str) and row['test_type'].startswith('[')
    #         else (row.get('test_type') if not pd.isna(row.get('test_type')) else ["General"])
    #     })

    # return {"query": q, "recommendations": recommendations}


    # Build response
    recommendations = []
    for idx in selected[:top_k]:
        row = catalog_df.iloc[idx]

        # ✅ safer parsing for test_type
        test_type_value = row.get('test_type', '["General"]')
        parsed_test_type = ["General"]
        if isinstance(test_type_value, str):
            try:
                # Try to parse JSON if it's valid
                parsed = json.loads(test_type_value)
                if isinstance(parsed, list):
                    parsed_test_type = parsed
                elif isinstance(parsed, str):
                    parsed_test_type = [parsed]
            except Exception:
                # fallback: if it's a plain string (like 'Technical'), use it directly
                parsed_test_type = [test_type_value.strip()] if test_type_value.strip() else ["General"]
        elif not pd.isna(test_type_value):
            parsed_test_type = [str(test_type_value)]
        
        recommendations.append({
            "url": row['url'],
            "name": row['name'],
            "adaptive_support": row.get('adaptive_support', 'No'),
            "description": row.get('description', ''),
            "duration": int(row.get('duration', 30)),
            "remote_support": row.get('remote_support', 'Yes'),
            "test_type": parsed_test_type
        })

    return {"query": q, "recommendations": recommendations}
