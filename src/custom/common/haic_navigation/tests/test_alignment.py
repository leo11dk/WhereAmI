import math,unittest
import json
from pathlib import Path
import tempfile
import numpy as np
from haic_navigation.map_alignment import fit_alignment,validate_alignment,calibrate_file

class AlignmentTests(unittest.TestCase):
    def test_known_rotation_translation(self):
        a=np.array([[0,0],[3,0],[0,4.]])
        yaw=.7;r=np.array([[math.cos(yaw),-math.sin(yaw)],[math.sin(yaw),math.cos(yaw)]])
        b=a@r.T+[16,11]
        d=fit_alignment(a,b)
        np.testing.assert_allclose(d['world_from_map'],[16,11,yaw],atol=1e-10)
    def test_not_enough_geometry(self):
        with self.assertRaises(ValueError):fit_alignment([[0,0],[.1,0]],[[0,0],[.1,0]])
    def test_bad_correspondence_scale(self):
        with self.assertRaises(ValueError):fit_alignment([[0,0],[3,0]],[[0,0],[7,0]])
    def test_calibration_cannot_follow_remap(self):
        d=dict(world_from_map=[0,0,0],verified=True,map_id='old',rms_m=0)
        with self.assertRaises(ValueError):validate_alignment(d,'new')
        d['verified']=False
        with self.assertRaises(ValueError):validate_alignment(d,'old')

class NamedAlignmentTests(unittest.TestCase):
    def inputs(self, directory, **overrides):
        (directory / 'map_manifest.json').write_text(json.dumps({'map_id': 'test-map'}))
        # These observed points correspond to a known 90-degree map/world rotation.
        values = dict(
            map_points=[[21.5, -15.0], [14.5, -15.0]],
            landmark_ids=['north_room_entrance', 'middle_room_entrance'],
        )
        values.update(overrides)
        path = directory / 'observations.json'
        path.write_text(json.dumps(values))
        return path

    def test_identified_landmarks_fit_and_preserve_coordinate_provenance(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            path = self.inputs(directory)
            result = calibrate_file(directory, path, confirm=True)
            np.testing.assert_allclose(result['world_from_map'], [3, -4, math.pi/2], atol=1e-10)
            self.assertEqual(result['map_id'], 'test-map')
            self.assertEqual(result['landmark_ids'][0], 'north_room_entrance')
            self.assertIn('public_map_readme_blob_sha', result)
            self.assertTrue((directory / 'world_alignment.json').is_file())

    def test_unconfirmed_or_ambiguous_reference_input_does_not_write_alignment(self):
        for overrides, confirm in [
            ({}, False),
            ({'world_points': [[18, 17.5], [18, 10.5]]}, True),
            ({'landmark_ids': ['north_room_entrance', 'north_room_entrance']}, True),
        ]:
            with self.subTest(overrides=overrides), tempfile.TemporaryDirectory() as temp:
                directory = Path(temp)
                path = self.inputs(directory, **overrides)
                with self.assertRaises(ValueError):
                    calibrate_file(directory, path, confirm=confirm)
                self.assertFalse((directory / 'world_alignment.json').exists())


if __name__=='__main__':unittest.main()
