"""Which failures of the CORINE service are asked again. A local server stands in for it."""

from http.client import HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from pandion import cems_catalog

PAGE = b'{"type": "FeatureCollection", "features": []}'
BOX = (0.0, 40.0, 0.1, 40.1)


class CorineRequestTests(unittest.TestCase):
    def serve(self, *answers):
        """Answer each request with the next status, None to drop the connection; the last one repeats."""
        requests = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                status = answers[min(len(requests), len(answers) - 1)]
                requests.append(status)
                if status is None:
                    self.close_connection = True
                    return
                self.send_response(status)
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        Thread(target=server.serve_forever, daemon=True).start()
        for patcher in (patch.object(cems_catalog, "CLC2018_QUERY_URL", f"http://127.0.0.1:{server.server_port}/query"),
                        patch.dict("os.environ", {"no_proxy": "127.0.0.1"}),
                        patch.object(cems_catalog.time, "sleep")):
            patcher.start()
            self.addCleanup(patcher.stop)
        return requests

    def test_refused_requests_are_not_repeated(self):
        for status in (400, 403, 404):
            with self.subTest(status=status):
                requests = self.serve(status)
                with self.assertRaises(HTTPError) as caught:
                    cems_catalog._clc2018_query(BOX, "1=1")
                self.assertEqual((len(requests), caught.exception.code), (1, status))
                self.assertIn("--clc2018", str(caught.exception))

    def test_passing_failures_are_asked_again(self):
        for failure in (408, 429, 500, 503, None):
            with self.subTest(failure=failure):
                requests = self.serve(failure, failure, 200)
                self.assertEqual(cems_catalog._clc2018_query(BOX, "1=1"), [])
                self.assertEqual(len(requests), 3)

    def test_a_failure_that_stays_is_given_up_after_six_requests(self):
        for failure in (429, 503, None):
            with self.subTest(failure=failure):
                requests = self.serve(failure)
                with self.assertRaises((OSError, HTTPException)):
                    cems_catalog._clc2018_query(BOX, "1=1")
                self.assertEqual(len(requests), 6)


if __name__ == "__main__":
    unittest.main()
