"""Checks for family weighting and the joint sufficient-count bootstrap."""
import sys
from pathlib import Path
import unittest
import importlib.util
import tempfile
from unittest.mock import patch
import numpy as np
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from research_comparison import CONDITIONS, GROUPS, aggregate, bootstrap_scores


class ResearchComparisonTests(unittest.TestCase):
    def test_interrupted_archive_write_preserves_previous_predictions(self):
        spec=importlib.util.spec_from_file_location('research_evaluator',Path(__file__).resolve().parents[1]/'src/22_research_questions_validation.py')
        evaluator=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluator)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'paired_predictions.npz'
            evaluator.save_predictions(path,predictions=np.array([0,1,0]))
            original=path.read_bytes()
            with patch.object(evaluator.np,'savez_compressed',side_effect=RuntimeError('interrupted write')):
                with self.assertRaises(RuntimeError):evaluator.save_predictions(path,predictions=np.array([1,1,1]))
            self.assertEqual(path.read_bytes(),original)
            np.testing.assert_array_equal(np.load(path)['predictions'],[0,1,0])

    def test_fixed_grid_and_equal_family_weighting(self):
        self.assertEqual(len(CONDITIONS),37)
        self.assertEqual(len({c['name'] for c in CONDITIONS}),37)
        values=np.array([1. if c['group']=='motion' else 0. for c in CONDITIONS])
        result=aggregate(values)
        self.assertEqual(len(GROUPS),8)
        self.assertAlmostEqual(result['balanced_degraded'],1/7)
        self.assertNotAlmostEqual(result['balanced_degraded'],9/36)

    def test_joint_weight_bootstrap_equals_explicit_resampled_sklearn_metrics(self):
        rng=np.random.default_rng(3)
        labels=np.array([0,0,1,1,0,1,0,1])
        p=rng.integers(0,2,(len(labels),2,len(CONDITIONS)))
        point,draws=bootstrap_scores(labels,p,resamples=4,seed=11,batch=2)
        generator=np.random.default_rng(11)
        weights=generator.multinomial(len(labels),np.full(len(labels),1/len(labels)),size=4)
        for metric_index,metric in enumerate([accuracy_score,lambda y,z:f1_score(y,z,labels=[0,1],average='macro',zero_division=0)]):
            original=aggregate(np.array([[metric(labels,p[:,m,c]) for c in range(len(CONDITIONS))] for m in range(2)]))
            for group in original:np.testing.assert_allclose(point[metric_index][group],original[group])
            for draw,w in enumerate(weights):
                idx=np.repeat(np.arange(len(labels)),w)
                explicit=aggregate(np.array([[metric(labels[idx],p[idx,m,c]) for c in range(len(CONDITIONS))] for m in range(2)]))
                for group in explicit:np.testing.assert_allclose(draws[metric_index][group][draw],explicit[group])

    def test_identical_pipelines_have_zero_paired_difference(self):
        y=np.array([0,1,0,1]);one=np.tile(y[:,None,None],(1,1,len(CONDITIONS)))
        _,draws=bootstrap_scores(y,np.repeat(one,2,axis=1),resamples=10,batch=3)
        for metric in draws:
            for samples in metric.values():np.testing.assert_array_equal(samples[:,0]-samples[:,1],0)


if __name__=='__main__':unittest.main()
