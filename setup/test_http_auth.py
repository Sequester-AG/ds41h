"""Run with the patched serving environment. No engine or model required."""
import re
import sys
import unittest
from argparse import Namespace
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.responses import PlainTextResponse
from starlette.routing import Mount
from vllm.entrypoints.serve.middleware.register import init_entrypoints_middleware

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "fpr"))


class HTTPAuthTest(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        args = Namespace(
            api_key=["test-key"], middleware=["adapter.edge_guard.EdgeGuard"],
            allowed_origins=["*"], allowed_methods=["*"], allowed_headers=["*"],
            allow_credentials=False, enable_request_id_headers=False,
        )
        init_entrypoints_middleware(args, app, ())

        @app.get("/health")
        @app.get("/v1/models")
        def ok():
            return {}

        self.metrics_calls = 0

        async def metrics(scope, receive, send):
            self.metrics_calls += 1
            await PlainTextResponse("test_metric 1")(scope, receive, send)

        # Match vLLM's Prometheus mount, including the slashless URL.
        route = Mount("/metrics", metrics)
        route.path_regex = re.compile("^/metrics(?P<path>.*)$")
        app.routes.append(route)
        self.client = self.enterContext(TestClient(app, follow_redirects=False))

    def test_unauthenticated_options_never_dispatch(self):
        for path in ("/metrics", "/metrics/", "/health", "/v1/models", "/v1/other", "/other"):
            for headers in ({}, {"Authorization": "Bearer wrong"},
                            {"Origin": "https://example.org", "Access-Control-Request-Method": "GET"}):
                with self.subTest(path=path, headers=headers):
                    response = self.client.options(path, headers=headers)
                    self.assertEqual(response.status_code, 401)
                    self.assertEqual(response.json(), {"error": "Unauthorized"})
                    self.assertNotIn("allow", response.headers)
                    self.assertNotIn("location", response.headers)
        self.assertEqual(self.metrics_calls, 0)

    def test_health_and_authorized_requests(self):
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.client.get("/metrics").status_code, 401)
        self.assertEqual(self.client.get("/v1/models").status_code, 401)
        key = {"Authorization": "Bearer test-key"}
        self.assertEqual(self.client.get("/metrics", headers=key).text, "test_metric 1")
        self.assertEqual(self.client.get("/v1/models", headers=key).status_code, 200)
        self.assertEqual(self.client.options("/v1/models", headers=key).status_code, 405)
        self.assertEqual(self.client.get("/other", headers=key).status_code, 404)


if __name__ == "__main__":
    unittest.main()
