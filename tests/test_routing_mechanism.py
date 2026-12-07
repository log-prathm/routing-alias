import unittest
import numpy as np
import torch
from scipy import sparse
from evaluate_crossfit_stability import nearest_crossfit, hungarian_crossfit, validate_splits
from evaluate_sae_stability import feature_occupancy
from routing_controls import select_center_updates
from run_routing_mechanism import encode, center_update, contraction_control
from gsd_historical.splat import GaussianSplatDict
from run_decoder_controls import qr_audit


def run(a):
    binary, supports, _ = feature_occupancy(sparse.csr_matrix(np.array(a, dtype=np.float32)))
    return {'binary': binary, 'supports': supports}


class CorrespondenceTests(unittest.TestCase):
    def test_permutation(self):
        a = run([[1,0],[1,0],[0,1],[0,1]])
        b = run([[0,1],[0,1],[1,0],[1,0]])
        for fn in (nearest_crossfit, hungarian_crossfit):
            self.assertEqual(fn(a,b,a,b,1)['heldout_symmetric_all_source_mass_iou'], 1)

    def test_missing_mass_counts_as_zero(self):
        a = run([[1,0],[1,0],[0,1],[0,1]])
        b = run([[1],[1],[0],[0]])
        for fn in (nearest_crossfit, hungarian_crossfit):
            result=fn(a,b,a,b,1)
            self.assertEqual(result['heldout_symmetric_weighted_iou'],1)
            self.assertEqual(result['left_to_right_heldout']['all_source_mass_weighted_iou'],.5)
            self.assertEqual(result['heldout_symmetric_all_source_mass_iou'],.75)
            self.assertEqual(result['left_to_right_heldout']['n_unmatched_eligible'],1)

    def test_discovery_mapping_is_not_refitted_on_score(self):
        a=run([[1,0],[1,0],[0,1],[0,1]])
        b=run([[0,1],[0,1],[1,0],[1,0]])
        self.assertEqual(nearest_crossfit(a,a,a,b,1)['heldout_symmetric_all_source_mass_iou'],0)

    def test_split_and_merge(self):
        a=run([[1,0],[1,0],[0,1],[0,1]])
        b=run([[1,0,0],[0,1,0],[0,0,1],[0,0,1]])
        self.assertEqual(nearest_crossfit(a,b,a,b,1)['heldout_symmetric_all_source_mass_iou'],.75)
        self.assertEqual(hungarian_crossfit(a,b,a,b,1)['heldout_symmetric_all_source_mass_iou'],.6875)

    def test_duplicates_and_dead_units(self):
        a=run([[1,0],[1,0],[0,1],[0,1]])
        b=run([[1,1,0,0],[1,1,0,0],[0,0,1,0],[0,0,1,0]])
        r=nearest_crossfit(a,b,a,b,1)
        self.assertEqual(r['heldout_symmetric_all_source_mass_iou'],1)
        self.assertLess(r['match_diagnostics']['symmetric_reciprocal_fraction'],1)
        self.assertLess(hungarian_crossfit(a,b,a,b,1)['heldout_symmetric_all_source_mass_iou'],1)

    def test_no_siblings(self):
        a=run([[1],[1]])
        for fn in (nearest_crossfit,hungarian_crossfit):
            r=fn(a,a,a,a,1,exclude_self=True)
            self.assertEqual(r['heldout_symmetric_all_source_mass_iou'],0)
            self.assertEqual(r['left_to_right_heldout']['n_scored'],0)

    def test_split_boundaries(self):
        validate_splits(114688,120000,80000,200000,100000,300000)
        with self.assertRaises(ValueError):
            validate_splits(114688,100000,100000,200000,100000,300000)


class TrainingTests(unittest.TestCase):
    def test_qr_audit_preserves_actual_legacy_path(self):
        torch.manual_seed(7)
        model=GaussianSplatDict(8,4,rank=2,top_m=2,tau=.1)
        with torch.no_grad():
            model.mu.normal_();model.U.normal_();model.V.normal_()
        old_v=model.V.detach().clone()
        result=qr_audit(model,torch.randn(16,8))
        self.assertGreater(result['legacy_reconstruction_jump_nmse'],1e-8)
        self.assertLess(result['compensated_reconstruction_jump_nmse'],1e-12)
        self.assertTrue(torch.equal(model.V,old_v))
        torch.testing.assert_close(model.U.transpose(1,2)@model.U,torch.eye(2).expand(4,2,2))

    def test_routing_is_independent_of_local_decoder(self):
        torch.manual_seed(11)
        model=GaussianSplatDict(8,4,rank=2,top_m=2,tau=.1)
        with torch.no_grad(): model.mu.normal_()
        x=torch.randn(16,8);before=model.encode(x)
        with torch.no_grad():
            model.U.normal_();model.V.normal_();model.log_amp.normal_()
        after=model.encode(x)
        self.assertTrue(torch.equal(before['idx'],after['idx']))
        self.assertTrue(torch.equal(before['w'],after['w']))

    def test_router_and_ema_match_historical_implementation(self):
        torch.manual_seed(4)
        model=GaussianSplatDict(16,12,rank=0,top_m=4,tau=.1)
        x=torch.randn(32,16);variance=x.var(0)
        with torch.no_grad():
            model.mu.normal_();model.lv.copy_(variance.log().expand_as(model.lv))
        enc=model.encode(x)
        idx,w,_=encode(x,model.mu,variance,4,.1)
        self.assertTrue(torch.equal(idx,enc['idx']))
        torch.testing.assert_close(w,enc['w'],atol=1e-7,rtol=2e-5)
        mu=model.mu.detach().clone()
        center_update(x,mu,idx,w,.1)
        model.ema_centers_(x,enc['idx'],enc['w'],alpha=.1)
        torch.testing.assert_close(mu,model.mu,atol=1e-6,rtol=1e-5)

    def test_shared_target_contraction(self):
        self.assertLess(contraction_control()['max_abs_error'],1e-12)

    def test_random_one_preserves_data_rng(self):
        idx=torch.arange(8).repeat(1000,1);w=torch.ones_like(idx,dtype=torch.float32)
        before=torch.get_rng_state().clone()
        generator=torch.Generator().manual_seed(17)
        selected,weights,multiplier=select_center_updates(idx,w,'random_one',generator)
        self.assertTrue(torch.equal(before,torch.get_rng_state()))
        self.assertEqual(selected.shape,(1000,1));self.assertEqual(multiplier,1)
        self.assertEqual(len(selected.unique()),8)
        self.assertTrue(torch.equal(weights,torch.ones_like(weights)))
        self.assertEqual(select_center_updates(idx,w,'all_rate')[2],1/8)

if __name__=='__main__': unittest.main()
