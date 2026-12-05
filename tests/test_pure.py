"""Unit tests for pure logic (no DB, no models, no API key needed)."""
import math

from app.fusion import reciprocal_rank_fusion
from app.matching import compare_skills, experience_fit, match_score, normalize_skill, skill_in_text
from evals.metrics import mrr_at_k, ndcg_at_k, percentile, recall_at_k
from evals.parser_scoring import list_f1, score_resume, similar


# ---------- Gemini schema conversion ----------
def test_gemini_schema_keeps_field_named_title():
    from app.llm import gemini_schema

    schema = {
        "title": "Resume", "type": "object",
        "properties": {"jobs": {"type": "array", "items": {"$ref": "#/$defs/Job"}}},
        "$defs": {"Job": {"title": "Job", "type": "object",
                          "properties": {"title": {"title": "Title", "type": "string"},
                                         "default": {"type": "string", "default": "x"}}}},
    }
    out = gemini_schema(schema)
    job = out["properties"]["jobs"]["items"]
    assert set(job["properties"]) == {"title", "default"}
    assert "title" not in out and "title" not in job and "$defs" not in out
    assert job["properties"]["title"] == {"type": "string"}


# ---------- fusion ----------
def test_rrf_rewards_agreement():
    fused = dict(reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]], k=60))
    assert fused[1] > fused[3] > fused[2]
    assert math.isclose(fused[1], 1 / 61 + 1 / 62)
    assert 4 in fused


def test_rrf_is_deterministic_on_ties():
    assert [d for d, _ in reciprocal_rank_fusion([["a"], ["b"]])] == ["a", "b"]


# ---------- metrics ----------
def test_ndcg_perfect_and_worst():
    qrels = {"a": 3, "b": 2, "c": 0}
    assert ndcg_at_k(["a", "b", "c"], qrels, 10) == 1.0
    assert ndcg_at_k(["c", "x"], qrels, 10) == 0.0
    assert ndcg_at_k(["a"], {"z": 0}, 10) is None


def test_ndcg_order_matters():
    qrels = {"a": 3, "b": 1}
    assert ndcg_at_k(["b", "a"], qrels, 10) < ndcg_at_k(["a", "b"], qrels, 10)


def test_recall_and_mrr():
    qrels = {"a": 3, "b": 2, "c": 1}
    assert recall_at_k(["a", "x", "c"], qrels, 20) == 0.5  # c (grade 1) is not relevant
    assert mrr_at_k(["x", "b"], qrels, 10) == 0.5
    assert recall_at_k(["a"], {"c": 1}, 20) is None


def test_percentile():
    assert percentile([1, 2, 3, 4, 5], 50) == 3
    assert percentile(list(range(1, 101)), 95) == 95.05


# ---------- skill matching ----------
def test_skill_boundaries():
    text = "we use javascript, postgresql and c++ daily"
    assert skill_in_text("javascript", text)
    assert not skill_in_text("java", text)
    assert not skill_in_text("sql", text)  # inside "postgresql"
    assert skill_in_text("c++", text)


def test_aliases():
    assert normalize_skill("  K8s ") == "kubernetes"
    assert skill_in_text("kubernetes", "experience with k8s clusters")
    assert skill_in_text("postgresql", "postgres experience")


def test_compare_skills():
    out = compare_skills(["Python", "Postgres", "Figma"], "Senior engineer: Python, PostgreSQL, Kafka, AWS.")
    assert out["matched_skills"] == ["postgresql", "python"]
    assert set(out["missing_skills"]) == {"kafka", "aws"}
    assert out["skill_coverage"] == 0.5


def test_experience_fit_and_score():
    assert experience_fit(4, "Mid-Senior level")["fit"] == "good"
    assert experience_fit(0.5, "Mid-Senior level")["fit"] == "under"
    assert experience_fit(None, "Entry level")["fit"] == "unknown"
    assert match_score(1.0, 0.9) == 100
    assert match_score(None, None) is None


# ---------- parser scoring ----------
def test_list_f1():
    assert list_f1(["Python", "SQL"], ["python", "sql"], lambda a, b: similar(a, b)) == 1.0
    assert list_f1([], [], similar) == 1.0
    assert list_f1(["a"], [], similar) == 0.0


def test_score_resume():
    gold = {"name": "Jane Doe", "email": "j@x.com", "phone": "+1 (555) 123-4567", "location": "NYC",
            "total_years_experience": 5, "skills": ["Python", "SQL"], "certifications": [],
            "experience": [{"title": "Engineer", "company": "Acme"}], "education": []}
    pred = {**gold, "phone": "555-123-4567", "total_years_experience": 5.8, "skills": ["python"]}
    s = score_resume(pred, gold)
    assert s["phone"]["correct"] and s["total_years_experience"]["correct"]
    assert not s["skills"]["correct"]  # F1 = 0.667 < 0.8
    assert s["experience"]["correct"] and s["education"]["correct"]


def test_network_errors_detected_for_httpx_and_forks():
    from app.llm import _is_network_error

    class TransportError(Exception): ...
    class ConnectError(TransportError): ...

    assert _is_network_error(ConnectError("dns"))
    assert not _is_network_error(ValueError("bad"))
