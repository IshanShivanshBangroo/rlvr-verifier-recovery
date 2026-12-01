"""Reporting gates and exact display checks, without invented research outputs."""
import json
import unittest
from pathlib import Path
from unittest.mock import patch

import render_followup as report


class ReportingTests(unittest.TestCase):
    def test_pending_analysis_is_never_rendered(self):
        with patch.object(Path,'read_text',side_effect=[json.dumps({'status':'pending'}),json.dumps({'status':'passed'})]):
            with self.assertRaisesRegex(ValueError,'completed frozen analysis'):
                report.load_verified(Path('/unused'),Path('/unused/audit.json'))

    def test_failed_independent_audit_is_never_rendered(self):
        receipt={'status':'complete','evaluation_records':147456}
        with patch.object(Path,'read_text',side_effect=[json.dumps(receipt),json.dumps({'status':'failed','scoring_disagreements':1})]):
            with self.assertRaisesRegex(ValueError,'passed independent scoring audit'):
                report.load_verified(Path('/unused'),Path('/unused/audit.json'))

    def test_interval_format_preserves_signed_bounds(self):
        self.assertEqual(report.ci_text({'bootstrap_95_low_pp':'-0.4557291667','bootstrap_95_high_pp':'.7486979167'}),'[-0.456, 0.749]')

    def test_nonfinite_and_fractional_count_are_rejected(self):
        with self.assertRaisesRegex(ValueError,'Nonfinite'):report.number({'value':'nan'},'value')
        with self.assertRaisesRegex(ValueError,'Nonintegral'):report.integer({'value':'1.5'},'value')

    def test_false_flag_is_not_truthy_text(self):
        self.assertFalse(report.flag('False'))
        self.assertTrue(report.flag('True'))
        with self.assertRaises(ValueError):report.flag('unknown')


if __name__=='__main__':unittest.main()
