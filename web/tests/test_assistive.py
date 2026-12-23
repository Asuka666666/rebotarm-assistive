import importlib.util
import json
from pathlib import Path
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

WEB_DIR = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('rebotarm_test_server_assistive', WEB_DIR / 'server.py')
server = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(server)


class AssistiveApiTests(unittest.TestCase):
    def setUp(self):
        self.httpd = server.WebServer(('127.0.0.1', 0), server.DemoBridge())
        self.port = self.httpd.server_address[1]
        self.base = f'http://127.0.0.1:{self.port}'
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)

    def _request(self, path, method='GET', payload=None, headers=None):
        req_headers = dict(headers or {})
        body = None
        if payload is not None:
            body = json.dumps(payload).encode('utf-8')
            req_headers['Content-Type'] = 'application/json'
        req = Request(self.base + path, data=body, headers=req_headers, method=method)
        try:
            with urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode('utf-8'))
        except HTTPError as err:
            return err.code, json.loads(err.read().decode('utf-8'))

    def test_status_endpoint_hides_credentials_and_exposes_project(self):
        code, data = self._request('/api/assistive')
        self.assertEqual(code, 200)
        self.assertEqual(data['status'], 'stopped')
        self.assertTrue(data['project_ready'])
        self.assertNotIn('password', data)
        self.assertNotIn('ws_port', data)

    def test_validation_rejects_bad_parameters_and_foreign_origin(self):
        code, _ = self._request('/api/assistive', headers={'Origin': 'https://evil.example'})
        self.assertEqual(code, 403)

        code, data = self._request('/api/assistive/start', method='POST', payload={'target': 'invalid', 'mode': 'dual'})
        self.assertEqual(code, 409)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/start', method='POST', payload={'target': 'sim', 'extra': 1})
        self.assertEqual(code, 400)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/action', method='POST', payload={'action': 'shell_exec'})
        self.assertEqual(code, 409)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/prompt', method='POST', payload={'text': '   '})
        self.assertEqual(code, 409)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/stop', method='POST', payload={})
        self.assertEqual(code, 200)
        self.assertTrue(data['success'])


if __name__ == '__main__':
    unittest.main()
