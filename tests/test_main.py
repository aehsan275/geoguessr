import subprocess
import sys


def test_main_lazy_imports_avoid_heavy_deps():
    code = (
        "import sys, main; "
        "assert main.main(['--help']) == 0; "
        "assert 'scipy' not in sys.modules and 'duckdb' not in sys.modules; "
        "assert 'torch' not in sys.modules and 'timm' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
