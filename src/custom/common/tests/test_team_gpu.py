import unittest
from unittest.mock import patch

from custom.common import team_gpu as gpu
from custom.planner import planner


class TeamGpuTests(unittest.TestCase):
    def test_numbered_prompt_never_starts_actions(self):
        with patch.object(planner, 'chat') as model:
            for text in ('Please run mission 3.', 'mission #2', 'Mission one', 'missions 1 and 3'):
                with self.assertRaises(ValueError):
                    planner.plan(text)
            model.assert_not_called()

    def test_planner_keeps_coordinates_and_order(self):
        with patch.object(planner, 'chat') as model:
            model.side_effect = [
                '{"steps":[{"mission":1,"goal":[16,12],"color":null}]}',
                '{"steps":[{"mission":2,"goal":null,"color":"green"}]}',
            ]
            self.assertEqual(planner.plan("Walk to (15.125, 12), then find the green cone."),
                             [(1, {"goal": [15.125, 12.]}), (2, {"color": "green"})])

    def test_block_public_urls_cloud_models_and_credentials(self):
        with patch.object(gpu, "HTTPConnection") as socket, patch.object(gpu, 'forwarded_port') as ssh:
            for url in ("https://api.example.com", "http://user@localhost:8000",
                        "http://127.0.0.1.example.org:80", "http://127.0.0.1:80/other"):
                with self.assertRaises(ValueError):
                    gpu.chat({"model":"qwen3.5:4b"}, timeout=1, override=url)
            with self.assertRaises(ValueError):
                gpu.chat({"model":"qwen:cloud"}, timeout=1)
            socket.assert_not_called()
            ssh.assert_not_called()

    def test_forwarding_and_redirect_handling(self):
        with patch.object(gpu, "HTTPConnection") as connect, patch.object(gpu, "forwarded_port", return_value=19200) as port:
            conn = connect.return_value
            reply = conn.getresponse.return_value
            reply.status = 200
            reply.read.return_value = b'{"message":{"content":"hello"}}'
            self.assertEqual(gpu.chat({"model":"qwen3.5:4b"}, timeout=5), "hello")
            port.assert_called_once_with(11446)
            connect.assert_called_once_with("127.0.0.1", 19200, timeout=5)
            self.assertEqual(conn.request.call_args.args, ("POST", "/api/chat"))
            reply.status = 302
            with self.assertRaises(RuntimeError):
                gpu.chat({"model":"qwen3.5:4b"}, timeout=5, override="http://127.0.0.1:11111")
            self.assertEqual(conn.request.call_count, 2)
            self.assertEqual(conn.close.call_count, 2)

    def test_only_close_owned_ssh(self):
        with patch.dict(gpu._tunnels, {}, clear=True), patch.object(gpu, "subprocess") as sub, \
             patch.object(gpu, "socket") as net, patch.object(gpu.atexit, "register") as hook:
            proc = sub.Popen.return_value
            proc.poll.return_value = None
            net.socket.return_value.__enter__.return_value.getsockname.return_value = ("127.0.0.1", 45678)
            for _ in range(2):
                self.assertEqual(gpu.forwarded_port(11446), 45678)
            sub.Popen.assert_called_once()
            args = sub.Popen.call_args.args[0]
            self.assertEqual(args[-1], "gpu-team14")
            self.assertIn("StrictHostKeyChecking=yes", args)
            self.assertTrue(any("team_gpu_known_hosts" in option for option in args))
            self.assertIn("127.0.0.1:45678:127.0.0.1:11446", args)
            hook.assert_called_once_with(gpu._close, proc)
            gpu._close(proc)
            proc.terminate.assert_called_once()
