import unittest
from unittest.mock import patch
import numpy as np
from extract_activations import article_inputs


class Tokenizer:
    def encode(self, text, **kwargs):
        return list(range(int(text)))


class DocumentTests(unittest.TestCase):
    @patch('extract_activations.collect_documents', return_value={0: '270', 1: '200'})
    def test_no_document_splicing_and_tail_discard(self, _collect):
        docs = [{'source_rows': [0], 'n_windows': 2}, {'source_rows': [1], 'n_windows': 1}]
        output = article_inputs(Tokenizer(), None, docs, 384)
        np.testing.assert_array_equal(output['document_ids'], np.repeat([0, 0, 1], 128))
        np.testing.assert_array_equal(output['token_offsets'], np.r_[np.arange(256), np.arange(128)])
        windows = output['document_ids'].reshape(-1, 128)
        self.assertFalse((windows[:, 1:] != windows[:, :-1]).any())

    @patch('extract_activations.collect_documents', return_value={0: '1000'})
    def test_caps_documents_and_refuses_recycling(self, _collect):
        docs = [{'source_rows': [0], 'n_windows': 5}]
        with self.assertRaises(ValueError):
            article_inputs(Tokenizer(), None, docs, 640)
        docs[0]['n_windows'] = 4
        self.assertEqual(len(article_inputs(Tokenizer(), None, docs, 512)['token_ids']), 512)
        with self.assertRaises(ValueError):
            article_inputs(Tokenizer(), None, docs, 640)


class CrossModelMetricTests(unittest.TestCase):
    def test_tie_average_uses_all_discovery_maximizers(self):
        from scipy import sparse
        from evaluate_cross_model import tie_stat
        d=sparse.csr_matrix(np.tile([1.,1.,1.],(30,1)))
        s=sparse.csr_matrix([[1.,1.,0.]]*20+[[0.,0.,1.]]*10)
        z=tie_stat(d,s)
        self.assertAlmostEqual(z['tie_average'],.4)
        self.assertAlmostEqual(z['lower'],0)
        self.assertAlmostEqual(z['upper'],.8)

    def test_variable_degree_curveball_margins(self):
        from scipy import sparse
        from evaluate_cross_model import shuffled
        x=sparse.csr_matrix(np.array([[1,0,0,0],[0,1,1,0],[0,0,0,0],[1,1,0,1],[0,0,1,1]],dtype=np.float32))
        y=shuffled(x,40,123)
        np.testing.assert_array_equal(np.asarray(x.sum(0)),np.asarray(y.sum(0)))
        np.testing.assert_array_equal(np.asarray(x.sum(1)),np.asarray(y.sum(1)))
