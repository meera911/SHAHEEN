"""Check crop geometry, feature comparability and the bounded diagnostic plan."""
import json
import math
import unittest
from region_probe_8b import crop_rectangle,pool_visual,prepare,OUT


class RegionProbeTests(unittest.TestCase):
    def test_border_crops_keep_all_targets_and_stay_inside_source(self):
        cases=[(1920,1080,[(0,10,120,100)]),(1920,1080,[(1700,900,1920,1080)]),
            (720,1280,[(10,10,100,70),(550,1100,720,1280)])]
        for width,height,boxes in cases:
            left,top,right,bottom=crop_rectangle(boxes,width,height)
            self.assertTrue(0<=left<right<=width and 0<=top<bottom<=height)
            for x1,y1,x2,y2 in boxes:
                self.assertTrue(left<=x1<x2<=right and top<=y1<y2<=bottom)
            self.assertGreaterEqual((right-left)*(bottom-top),width*height*.09)

    def test_absent_targets_use_full_frame_and_invalid_boxes_fail(self):
        self.assertEqual(crop_rectangle([],1920,1080),(0,0,1920,1080))
        for boxes in [[(1,2,math.nan,4)],[(10,20,9,30)],[(0,0,2000,10)]]:
            with self.assertRaises(ValueError):crop_rectangle(boxes,1920,1080)

    def test_pooling_matches_the_existing_whole_frame_probe(self):
        import torch
        from probe_8b_categories import pooled_features
        torch.set_num_threads(2)
        visual=torch.randn(1312,7)
        self.assertTrue(torch.equal(pool_visual(visual),pooled_features(visual)))

    def test_plan_is_repeatable_and_uses_only_training_and_validation(self):
        first=prepare();signature=json.loads((OUT/'plan.json').read_text())['signature'];second=prepare()
        self.assertEqual(first,second)
        self.assertEqual(signature,json.loads((OUT/'plan.json').read_text())['signature'])
        self.assertEqual(first['training_sources'],48);self.assertEqual(first['validation_sources'],15)
        self.assertEqual({row['split'] for row in first['records']},{'train','validation'})
        self.assertTrue(first['boxes_used_for_cropping']);self.assertFalse(first['deployment_approved'])


if __name__=='__main__':unittest.main()
