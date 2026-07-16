from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[1]
KNOWLEDGE_PATH = PROJECT_ROOT / "data" / "fault_knowledge.csv"

TEXT_COLUMNS = [
    "fault_type",
    "display_name",
    "symptoms",
    "probable_causes",
    "recommended_checks",
    "recommended_actions",
]


def load_knowledge(path: Path = KNOWLEDGE_PATH) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {"severity", *TEXT_COLUMNS}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing knowledge columns: {', '.join(sorted(missing))}")
    if data[list(required)].isna().any().any():
        raise ValueError("Fault knowledge contains missing values")
    return data


def get_fault_entry(fault_type: str, path: Path = KNOWLEDGE_PATH) -> dict | None:
    data = load_knowledge(path)
    matches = data[data["fault_type"] == fault_type]
    return None if matches.empty else matches.iloc[0].to_dict()


def search_knowledge(
    query: str, top_k: int = 3, path: Path = KNOWLEDGE_PATH
) -> list[dict]:
    if not query.strip():
        raise ValueError("Knowledge query cannot be empty")

    data = load_knowledge(path)
    documents = data[TEXT_COLUMNS].astype(str).agg(" ".join, axis=1)
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
    document_vectors = vectorizer.fit_transform(documents)
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, document_vectors).ravel()

    ranked_indices = scores.argsort()[::-1][: max(1, min(top_k, len(data)))]
    results = []
    for index in ranked_indices:
        entry = data.iloc[index].to_dict()
        entry["retrieval_score"] = round(float(scores[index]), 4)
        results.append(entry)
    return results


def entries_for_faults(fault_types: list[str]) -> list[dict]:
    data = load_knowledge().set_index("fault_type")
    results = []
    for fault_type in dict.fromkeys(fault_types):
        lookup_type = fault_type if fault_type in data.index else "unknown_anomaly"
        results.append(data.loc[lookup_type].to_dict() | {"fault_type": lookup_type})
    return results


def main() -> None:
    for result in search_knowledge("信号正常但是干扰大，SINR很低"):
        print(
            result["display_name"],
            result["severity"],
            result["retrieval_score"],
        )


if __name__ == "__main__":
    main()
