"""The primary display retires ability auto-predictions while retaining ROI refresh."""
import os
import subprocess
import sys


def test_default_refresh_models():
    env = {k: v for k, v in os.environ.items()
           if k not in {"OPS_PREDICT_ON_REFRESH", "OPS_EXPECTED_RETURN_ON_REFRESH"}}
    subprocess.run([sys.executable, "-c", "from horseracing_ops.config import CONFIG; "
                    "assert CONFIG.predict_on_refresh is False; "
                    "assert CONFIG.expected_return_on_refresh is True"], env=env, check=True)
