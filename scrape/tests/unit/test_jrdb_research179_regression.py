from pathlib import Path

from horseracing_scrape.jrdb import models
from horseracing_scrape.jrdb.layout import CURRENT_VERSION, all_layouts
from horseracing_scrape.jrdb.research179.catalog import build_catalog


def test_research_metadata_does_not_register_any_new_production_kind_or_attribute():
    before = [(lay.kind, tuple((f.name, f.target) for f in lay.fields)) for lay in all_layouts()]
    build_catalog()
    assert not {"CYB", "CHA", "SKB"} & CURRENT_VERSION.keys()
    assert before == [
        (lay.kind, tuple((f.name, f.target) for f in lay.fields)) for lay in all_layouts()
    ]
    assert not hasattr(models, "ResearchObservation")


def test_research_source_has_no_business_writer_or_training_dependency():
    folder = Path(__file__).resolve().parents[2] / "src/horseracing_scrape/jrdb/research179"
    source = "\n".join(p.read_text() for p in folder.glob("*.py"))
    assert "from horseracing_training" not in source
    assert "from sqlalchemy" not in source
    assert "_run_job(" not in source and "ingest_archive_bytes(" not in source
