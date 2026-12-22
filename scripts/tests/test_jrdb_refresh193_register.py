import pytest

from scripts.jrdb_refresh193.register import merge_code_hashes


def test_same_shared_source_retains_identical_pin():
    assert merge_code_hashes({"shared.py": "a"}, {"shared.py": "a", "new.py": "b"}) == {
        "shared.py": "a",
        "new.py": "b",
    }


def test_conflicting_shared_source_must_not_silently_override():
    with pytest.raises(ValueError, match="SOURCE_PIN_COLLISION"):
        merge_code_hashes({"shared.py": "a"}, {"shared.py": "different"})
