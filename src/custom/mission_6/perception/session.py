"""Lifecycle for Mission 6's private sensor processing; camera config is untouched."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


class PerceptionSession:
    def __init__(self, node, output=None):
        self.node = node
        self.output = Path(output) if output else Path('outputs/mission6') / time.strftime('%Y%m%dT%H%M%S')
        self.process = None
        self.log = None

    def __enter__(self):
        self.output.mkdir(parents=True, exist_ok=True)
        # A caller may already own the same production perception process.
        existing = self.node.get_publishers_info_by_topic('/mission6/root_state')
        if not existing:
            env = dict(os.environ)
            source = str(Path(__file__).resolve().parents[3])
            env['PYTHONPATH'] = source + os.pathsep + env.get('PYTHONPATH', '')
            self.log = (self.output / 'perception.log').open('w')
            self.process = subprocess.Popen(
                [sys.executable, '-m', 'custom.mission_6.perception.node', '--output', str(self.output / 'perception')],
                env=env, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        for topic, expected in [('/odom', 'haic_odometry'),
                                ('/mission6/root_state', 'mission6_sensor_perception'),
                                ('/mission6/ball_state', 'mission6_sensor_perception'),
                                ('/mission6/strike_ball_state', 'mission6_sensor_perception')]:
            publishers = self.node.get_publishers_info_by_topic(topic)
            if any(p.node_name != expected for p in publishers):
                self.__exit__(None, None, None)
                raise RuntimeError('Unexpected pose source on ' + topic)
        return self

    def audit(self):
        sources = {}
        for topic, expected in [('/odom', 'haic_odometry'),
                                ('/mission6/root_state', 'mission6_sensor_perception'),
                                ('/mission6/ball_state', 'mission6_sensor_perception'),
                                ('/mission6/strike_ball_state', 'mission6_sensor_perception')]:
            publishers = self.node.get_publishers_info_by_topic(topic)
            sources[topic] = [p.node_name for p in publishers]
            if len(publishers) != 1 or publishers[0].node_name != expected:
                raise RuntimeError('Expected one sensor source on ' + topic + ': ' + str(sources[topic]))
        (self.output / 'publisher_audit.json').write_text(json.dumps(sources, indent=2))

    def record(self, row):
        with (self.output / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(row) + '\n')

    def __exit__(self, *_):
        self.node.stop()
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGTERM)
            try:
                self.process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        if self.log is not None:
            self.log.close()
