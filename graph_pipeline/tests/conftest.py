"""pytest bootstrap: isolate step-module logging to a tmp dir.

Several step modules (e.g. s09's `_knn_distance_graph` / `_bridge_components`, which
s07i imports) call `config.setup_logging(...)` at import and write to a shared
`graph_pipeline/<name>.log`. Without this, running the test suite injects tiny
"testblob" fixture lines into the PRODUCTION step logs and confuses live-run
monitoring. conftest.py is imported by pytest before any test/step module, so
setting LANDSCAPE_LOG_DIR here routes all test-run logs to a throwaway tmp dir.
"""
import os
import tempfile

os.environ.setdefault("LANDSCAPE_LOG_DIR", tempfile.mkdtemp(prefix="ls_test_logs_"))
