import copy
from pathlib import Path
import unittest
import torch
from mmcv import Config
from mmdet.models import build_head

ROOT = Path(__file__).resolve().parent

class BaselineStructureIntraOrthTests(unittest.TestCase):
    def test_parameter_and_inference_parity(self):
        base = Config.fromfile(str(ROOT / 'baseline_test5.py'))
        cfg = Config.fromfile(str(ROOT / 'baseline_structure_intraorth_test5.py'))
        for br, rr in zip([base.model.roi_head, *base.model.extra_roi_heads],
                          [cfg.model.roi_head, *cfg.model.extra_roi_heads]):
            b = build_head(copy.deepcopy(br.bbox_head)).eval()
            h = build_head(copy.deepcopy(rr.bbox_head)).eval()
            self.assertEqual({k: tuple(v.shape) for k, v in b.named_parameters()},
                             {k: tuple(v.shape) for k, v in h.named_parameters()})
            with torch.no_grad():
                bp = dict(b.named_parameters())
                for name, parameter in h.named_parameters():
                    parameter.copy_(bp[name])
                x = torch.randn(3, 256, 7, 7)
                texts = torch.nn.functional.normalize(torch.randn(2, 512), dim=-1)
                rois = torch.zeros(3, 5)
                expected = b.forward_test(x, texts, rois)
                actual = h.forward_test(x, texts, rois)
                for left, right in zip(expected, actual):
                    if left is None:
                        self.assertIsNone(right)
                    else:
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
            self.assertFalse(hasattr(h, 'common_shared_fcs'))
            self.assertFalse(hasattr(h, 'private_task_readout'))
            del b, h

    def test_partial_labels_have_no_intraorth_and_known_labels_have_gradient(self):
        cfg = Config.fromfile(str(ROOT / 'baseline_structure_intraorth_test5.py'))
        h = build_head(copy.deepcopy(cfg.model.roi_head.bbox_head))
        h.preserve_missing_domains = True
        torch.manual_seed(3407)
        embedding = torch.randn(6, 512, requires_grad=True)
        labels = [torch.tensor([0, 0, 0, 0, 1, 1])]
        assigned = [torch.arange(4)]
        texts = torch.nn.functional.normalize(torch.randn(12, 512), dim=-1)
        anchors = dict(generic=texts[0], background=texts[1], domain=texts[2:],
                       domain_residual=texts[2:], domain_group_map=torch.arange(10))
        def loss(domains):
            return h.loss_dosl([embedding], [torch.randn(6, 2)], labels, assigned,
                [domains], anchors, None, [embedding], [torch.ones(4)],
                intraorth_embedding_list=[embedding])
        unknown = loss(torch.full((4,), -1))
        self.assertEqual(float(unknown['loss_dosl_intraorth']), 0)
        same_fine = loss(torch.zeros(4, dtype=torch.long))
        self.assertEqual(float(same_fine['loss_dosl_intraorth']), 0)
        known = loss(torch.arange(4))
        self.assertEqual(float(known['loss_dosl_con']), 0)
        self.assertGreater(float(known['loss_dosl_intraorth']), 0)
        gradient, = torch.autograd.grad(known['loss_dosl_intraorth'], embedding)
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(float(gradient.norm()), 0)

if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main()
