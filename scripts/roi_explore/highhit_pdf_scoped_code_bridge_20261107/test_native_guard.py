"""One new provenance invariant supplement; no original13 rerun or real input."""

import importlib.util
from pathlib import Path
import unittest

SOURCE = Path(__file__).with_name("bridge.py")
spec = importlib.util.spec_from_file_location("bridge_native_guard", SOURCE)
bridge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bridge)


class NativeGuardTests(unittest.TestCase):
    def test_none_id_implies_none_SHA_but_reverse_implication_is_not_required(self):
        bridge.native_backlink({"font_id_within_page": None, "font_sha256": None}, {})
        with self.assertRaisesRegex(ValueError, "missing_font_id_with_nonnull_SHA"):
            bridge.native_backlink(
                {"font_id_within_page": None, "font_sha256": "f" * 64}, {}
            )
        bridge.native_backlink(
            {"font_id_within_page": 0, "font_sha256": None}, {0: {"sha256": None}}
        )


if __name__ == "__main__":
    unittest.main()
