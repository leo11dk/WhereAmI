"""Exercise node shutdown without ROS, threads, sensors or a simulator."""

import ast
from pathlib import Path
from types import SimpleNamespace
import unittest


SOURCE = Path(__file__).resolve().parents[1] / 'haic_sensors/runtime.py'


class RuntimeTests(unittest.TestCase):
    def run_runtime(self, interrupt=False, conversion_error=False):
        events = []
        handlers = {}

        def set_handler(signum, handler):
            previous = handlers.get(signum, 'original')
            handlers[signum] = handler
            return previous

        signal = SimpleNamespace(SIGINT=2, SIGTERM=15, SIG_IGN='ignore',
                                 signal=set_handler)

        def spin(node):
            if interrupt:
                try:
                    handlers[signal.SIGINT](signal.SIGINT, None)
                except KeyboardInterrupt:
                    if not conversion_error:
                        raise
            if conversion_error:
                raise RuntimeError('native subscription conversion failed')

        node = SimpleNamespace(
            context=SimpleNamespace(ok=lambda: True),
            close=lambda: events.append('close'),
            destroy_node=lambda: events.append('destroy'))
        rclpy = SimpleNamespace(
            init=lambda **kwargs: None, spin=spin,
            try_shutdown=lambda: events.append('shutdown'))
        namespace = dict(
            signal=signal, rclpy=rclpy,
            SignalHandlerOptions=SimpleNamespace(NO=0),
            ExternalShutdownException=type('ExternalShutdownException', (Exception,), {}))
        tree = ast.parse(SOURCE.read_text())
        definitions = [item for item in tree.body if isinstance(item, ast.FunctionDef)]
        exec(compile(ast.Module(body=definitions, type_ignores=[]),
                     str(SOURCE), 'exec'), namespace)
        try:
            namespace['run_node'](lambda: node)
        finally:
            self.assertEqual(events, ['close', 'destroy', 'shutdown'])
            self.assertEqual(handlers, {2: 'original', 15: 'original'})

    def test_signal_shutdown_cleans_up_and_restores_handlers(self):
        self.run_runtime(interrupt=True)

    def test_native_conversion_error_after_stop_is_a_clean_shutdown(self):
        self.run_runtime(interrupt=True, conversion_error=True)

    def test_runtime_error_without_stop_is_reported(self):
        with self.assertRaisesRegex(RuntimeError, 'native subscription'):
            self.run_runtime(conversion_error=True)


if __name__ == '__main__':
    unittest.main()
