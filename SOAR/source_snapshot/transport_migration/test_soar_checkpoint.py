import unittest

from mmdet.utils.soar_checkpoint import migrate_objective_keys


class SoarCheckpointTests(unittest.TestCase):
    def test_legacy_detector_and_head_state(self):
        state = {
            'bhcl_major_prototypes': 3,
            'roi_head.bbox_head.visual_ort_delta_ref_weight': 2,
            'roi_head.bbox_head.support_buffer': 1,
        }
        migrate_objective_keys(state, '')
        self.assertIn('roi_head.bbox_head.visual_ort_delta_ref_weight', state)
        migrate_objective_keys(state, 'roi_head.bbox_head.')
        self.assertEqual(state, {
            'intersep_major_prototypes': 3,
            'roi_head.bbox_head.visual_intraorth_delta_ref_weight': 2,
            'roi_head.bbox_head.support_buffer': 1,
        })

    def test_renamed_state_takes_precedence(self):
        state = {'module.ort_group_proto_sum': 0,
                 'module.intraorth_group_proto_sum': 1}
        migrate_objective_keys(state, 'module.')
        self.assertEqual(state, {'module.intraorth_group_proto_sum': 1})
