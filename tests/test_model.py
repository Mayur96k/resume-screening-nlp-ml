"""Smoke tests for the text cleaning and the trained model (run: pytest -q)."""

import sys
from pathlib import Path

import joblib
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import clean_resume  # noqa: E402

MODEL = ROOT / "models" / "resume_classifier.joblib"


def test_clean_resume_removes_noise():
    text = "Skills: Python, SQL!! See https://example.com @john #hiring  café"
    assert clean_resume(text) == "skills python sql see caf"


@pytest.fixture(scope="module")
def pipeline():
    return joblib.load(MODEL)["pipeline"]


def test_model_has_25_categories(pipeline):
    assert len(pipeline.classes_) == 25


@pytest.mark.parametrize("text,expected", [
    ("Java developer: Core Java, J2EE, Spring Boot, Hibernate, Maven, JSP, Servlets, REST web services, "
     "multithreading, JDBC, Tomcat, Eclipse, object oriented programming", "Java Developer"),
    ("Advocate practising civil and criminal law, drafting petitions, legal notices, court hearings, "
     "high court and district court litigation, LLB, bar council", "Advocate"),
])
def test_obvious_resumes(pipeline, text, expected):
    assert pipeline.predict([clean_resume(text)])[0] == expected
