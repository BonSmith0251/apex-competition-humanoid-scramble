import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from env import sim as reference
from training.no_hand_audit import ContactMeter


class AuditTests(unittest.TestCase):
    def test_external_contact_and_self_contact(self):
        # Identical penetrating spheres: only the non-robot one counts.
        xml = '''<mujoco><worldbody><body name="pelvis"><freejoint/>
        <geom size=".01" mass="1" contype="0" conaffinity="0"/>
        <body name="left_elbow_link"><geom name="arm" size=".1"/></body>
        <body name="right_elbow_link" pos="1 0 0"><geom size=".1"/></body>
        </body><geom name="external" pos=".15 0 0" size=".1"/></worldbody></mujoco>'''
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        meter = ContactMeter(model)
        meter.observe(model, data)
        self.assertGreater(meter.peak, 1)
        self.assertGreater(meter.contact_samples, 0)
        meter.robot.add(0)
        before = meter.impulse
        meter.observe(model, data)
        self.assertEqual(before, meter.impulse)

    def test_instrumentation_preserves_cpu_trajectory(self):
        params = reference.instance_spec(0, 2, 924000)
        plain = reference.ParkourSim(params)
        measured = reference.ParkourSim(params)
        np.testing.assert_array_equal(plain.reset(), measured.reset())
        meter = ContactMeter(measured.model)
        original = mujoco.mj_step
        def observed(model, data):
            original(model, data)
            meter.observe(model, data)
        for _ in range(10):
            expected = plain.step(np.zeros(22))
            with patch.object(reference.mujoco, "mj_step", observed):
                actual = measured.step(np.zeros(22))
            np.testing.assert_array_equal(plain.data.qpos, measured.data.qpos)
            np.testing.assert_array_equal(expected.obs, actual.obs)
            self.assertEqual(expected.terminal_reason, actual.terminal_reason)

    def test_force_impulse_and_duration_are_separate(self):
        meter = ContactMeter.__new__(ContactMeter)
        meter.peak = meter.impulse = meter.duration = meter.contact_samples = 0
        meter.record(1e-8, .002)
        self.assertEqual(meter.contact_samples, 0)
        meter.record(100, .002)
        self.assertEqual(meter.contact_samples, 1)
        self.assertTrue(meter.support)


if __name__ == "__main__":
    unittest.main()
