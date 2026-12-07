import unittest
import numpy as np
import torch
from scipy import sparse
from evaluate_sibling_null import curveball, support, statistic, binary
from evaluate_crossfit_stability import nearest_crossfit
from run_matched_updates import quota_responsibilities, responsibility_update


class NullTests(unittest.TestCase):
    def test_fixed_margins_and_no_duplicate_neighbors(self):
        rng=np.random.default_rng(1)
        ids=np.array([sorted(rng.choice(12,4,replace=False)) for _ in range(101)],dtype=np.int32)
        shuffled=curveball(ids,40,123)
        np.testing.assert_array_equal(support(ids,12),support(shuffled,12))
        self.assertTrue((np.diff(shuffled,axis=1)>0).all())
        np.testing.assert_array_equal(shuffled,curveball(ids,40,123))
        self.assertFalse(np.array_equal(ids,shuffled))

    def test_two_row_exact_stationary_kernel(self):
        # One trade is a uniform choice of two of four exclusive neighbors.
        ids=np.array([[0,1],[2,3]],dtype=np.int32)
        counts={}
        for seed in range(6000):
            key=tuple(curveball(ids,1,seed)[0]);counts[key]=counts.get(key,0)+1
        self.assertEqual(len(counts),6)
        self.assertTrue(all(850<n<1150 for n in counts.values()),counts)

    def test_forced_overlap_remains_in_null(self):
        ids=np.tile([0,1],(10,1)).astype(np.int32)
        np.testing.assert_array_equal(curveball(ids,40,3),ids)
        self.assertEqual(statistic(ids,ids,3,min_support=1)['heldout']['all_source_iou'],1.)

    def test_optimized_full_pipeline_matches_reference(self):
        rng=np.random.default_rng(42)
        d=np.array([sorted(rng.choice(12,3,replace=False)) for _ in range(101)],dtype=np.int32)
        s=np.array([sorted(rng.choice(12,3,replace=False)) for _ in range(99)],dtype=np.int32)
        def pack(a):return {'binary':binary(a,12),'supports':support(a,12)}
        ref=nearest_crossfit(pack(d),pack(d),pack(s),pack(s),10,exclude_self=True)
        fast=statistic(d,s,12,10)
        self.assertAlmostEqual(fast['heldout']['all_source_iou'],ref['heldout_symmetric_all_source_mass_iou'])
        self.assertAlmostEqual(fast['heldout']['conditional_iou'],ref['heldout_symmetric_weighted_iou'])
        self.assertAlmostEqual(fast['discovery']['conditional_iou'],ref['discovery_symmetric_weighted_iou'])

    def test_crossfit_does_not_choose_best_score_sibling(self):
        d=np.array([[0,1]]*20+[[2,3]]*20,dtype=np.int32)
        s=np.array([[0,2]]*20+[[1,3]]*20,dtype=np.int32)
        result=statistic(d,s,4,1)
        self.assertEqual(result['discovery']['all_source_iou'],1.)
        self.assertEqual(result['heldout']['all_source_iou'],0.)


class QuotaTests(unittest.TestCase):
    def test_exact_per_center_budget_and_candidate_membership(self):
        shared=torch.tensor([[0,1],[0,1],[1,2],[0,2],[1,2],[0,2]])
        winner=torch.tensor([[0,1],[0,1],[1,2],[2,0],[1,2],[2,0]])
        weights=torch.tensor([[.1,.2],[.5,.2],[.3,.4],[.8,.1],[.7,.2],[.4,.2]])
        for weighted in [False,True]:
            a,b=quota_responsibilities(shared,winner,weights,4,2,np.random.default_rng(0),weighted)
            for j in range(4):
                torch.testing.assert_close(a[:,j][a[:,j]>0].sort().values,b[:,j][b[:,j]>0].sort().values,rtol=0,atol=0)
                self.assertTrue(all(j in shared[t].tolist() for t in torch.where(a[:,j]>0)[0]))
                self.assertTrue(all(winner[t,0]==j for t in torch.where(b[:,j]>0)[0]))
            self.assertTrue(((b>0).sum(1)<=1).all())
            self.assertEqual(int(a[:,3].sum()),0)
            x=torch.arange(18,dtype=torch.float32).reshape(6,3)
            ma=torch.zeros(4,3);mb=ma.clone()
            za=responsibility_update(x,ma,a,.1,torch.ones(3))
            zb=responsibility_update(x,mb,b,.1,torch.ones(3))
            for key in ['mass','squares','counts','touched']:
                torch.testing.assert_close(za[key],zb[key])
            self.assertTrue(torch.equal(ma[3],torch.zeros(3)))


if __name__=='__main__':unittest.main()
