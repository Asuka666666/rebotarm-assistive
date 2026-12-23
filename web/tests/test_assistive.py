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

    def test_pure_3d_rviz_config_strips_all_qt_panels(self):
        root = server._assistive_module.resolve_assistive_root()
        self.assertIsNotNone(root)
        cfg = server._assistive_module.build_pure_3d_rviz_config(root)
        self.assertEqual(cfg['Panels'], [])
        self.assertEqual(cfg['Window Geometry']['Width'], 1280)
        self.assertEqual(cfg['Window Geometry']['Height'], 800)

    def test_status_endpoint_hides_credentials_and_exposes_cameras(self):
        code, data = self._request('/api/assistive')
        self.assertEqual(code, 200)
        self.assertEqual(data['status'], 'stopped')
        self.assertTrue(data['project_ready'])
        self.assertEqual(set(data['cameras'].keys()), {'user', 'overhead', 'wrist'})
        self.assertNotIn('password', data)
        self.assertNotIn('ws_port', data)

    def test_validation_and_camera_guards(self):
        code, _ = self._request('/api/assistive', headers={'Origin': 'https://evil.example'})
        self.assertEqual(code, 403)

        code, _ = self._request('/api/assistive/camera/user', headers={'Origin': 'https://evil.example'})
        self.assertEqual(code, 403)

        code, data = self._request('/api/assistive/camera/user')
        self.assertEqual(code, 409)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/start', method='POST', payload={'target': 'invalid', 'mode': 'dual'})
        self.assertEqual(code, 409)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/params', method='POST', payload={'params': {'cup_x': 0.30}})
        self.assertEqual(code, 409)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/params', method='POST', payload={'bad': 1})
        self.assertEqual(code, 400)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/action', method='POST', payload={'action': 'shell_exec'})
        self.assertEqual(code, 409)
        self.assertFalse(data['success'])

        code, data = self._request('/api/assistive/stop', method='POST', payload={})
        self.assertEqual(code, 200)
        self.assertTrue(data['success'])

    def test_shared_hardware_launch_args_reuse_studio_driver(self):
        root = server._assistive_module.resolve_assistive_root()
        args = server._assistive_module.build_launch_args(
            root,
            execute_hardware=True,
            vision_mode='dual',
            arm_namespace='rebotarm_web_hardware',
            overhead_cam='/dev/v4l/by-id/test-cam',
        )
        self.assertIn('execute_hardware:=true', args)
        self.assertIn('arm_namespace:=rebotarm_web_hardware', args)
        self.assertIn('camera_device:=/dev/v4l/by-id/test-cam', args)
        self.assertIn('use_rviz:=false', args)

        sim_args = server._assistive_module.build_launch_args(root, execute_hardware=False)
        self.assertIn('execute_hardware:=false', sim_args)
        self.assertIn('use_moveit:=true', sim_args)

    def test_unconnected_global_hardware_refuses_assistive_start_with_clear_prompt(self):
        class FakeUnconnectedHardware:
            def state(self):
                return {'runtime': {'managed': True, 'kind': 'hardware', 'status': 'stopped', 'domain_id': 188, 'namespace': 'rebotarm_web_hardware'}}

        session = server.AssistiveSession(FakeUnconnectedHardware(), ('http://127.0.0.1:8088',))
        with self.assertRaises(ValueError) as ctx:
            session.start(vision_mode='dual')
        self.assertIn('真机连接', str(ctx.exception))


if __name__ == '__main__':
    unittest.main()
