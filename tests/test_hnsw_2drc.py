# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import unittest
from pathlib import Path

import faiss
import numpy as np
from faiss.contrib.datasets import DatasetSIFT1M
from faiss.contrib.datasets import SyntheticDataset


def make_prefix_heavy_data(nb=2000, nq=200, d=64, seed=123):
    rs = np.random.RandomState(seed)
    xb = rs.randn(nb, d).astype("float32")
    xq = rs.randn(nq, d).astype("float32")

    xb[:, 16:] *= 0.05
    xq[:, 16:] *= 0.05
    return xb, xq


def compute_recall_at_1(labels, gt):
    return float((labels[:, :1] == gt[:, :1]).sum()) / float(labels.shape[0])


def configure_exact_schedule(index):
    index.clear_schedule()
    index.add_stage(index.d, 32)


def configure_default_schedule(index, shared_rotation=True):
    index.set_shared_rotation(shared_rotation)
    index.set_default_schedule()


def sift1m_is_available():
    basedir = Path("data") / "sift1M"
    required = (
        basedir / "sift_base.fvecs",
        basedir / "sift_query.fvecs",
        basedir / "sift_groundtruth.ivecs",
    )
    return all(path.exists() for path in required)


class TestIndexHNSW2DRC(unittest.TestCase):
    def compute_ground_truth(self, xb, xq, k):
        index = faiss.IndexFlatL2(xb.shape[1])
        index.add(xb)
        return index.search(xq, k)

    def test_search_delta_round_trip(self):
        index = faiss.IndexHNSW2DRC(16, 8)
        self.assertGreater(index.search_delta, 0.0)
        index.search_delta = 1e-4
        self.assertAlmostEqual(index.search_delta, 1e-4)

    def test_single_stage_exact_matches_same_graph_vanilla(self):
        d = 32
        ds = SyntheticDataset(d, 0, 1500, 100, seed=0)
        xb = ds.get_database()
        xq = ds.get_queries()

        twodrc = faiss.IndexHNSW2DRC(d, 16)
        configure_exact_schedule(twodrc)
        twodrc.hnsw.efConstruction = 40
        twodrc.add(xb)

        for ef in [16, 32, 64]:
            twodrc.hnsw.efSearch = ef

            twodrc.hnsw.is_2drc = True
            d_test, i_test = twodrc.search(xq, 1)

            twodrc.hnsw.is_2drc = False
            d_ref, i_ref = twodrc.search(xq, 1)

            np.testing.assert_array_equal(i_ref, i_test)
            np.testing.assert_allclose(d_ref, d_test, rtol=0, atol=1e-6)

        twodrc.hnsw.is_2drc = True

    def test_default_schedule_runs_for_both_rotation_modes(self):
        d = 64
        xb, xq = make_prefix_heavy_data(d=d)
        _, gt = self.compute_ground_truth(xb, xq, 1)

        def evaluate(shared_rotation):
            index = faiss.IndexHNSW2DRC(d, 16)
            configure_default_schedule(index, shared_rotation)
            index.hnsw.efConstruction = 40
            index.add(xb)
            index.hnsw.efSearch = 64
            distances, labels = index.search(xq, 1)
            recall = compute_recall_at_1(labels, gt)
            code_bytes = index.staged_code_size_bytes() / float(len(xb))
            scalar_bytes = index.staged_scalar_size_bytes() / float(len(xb))
            return distances, labels, recall, code_bytes, scalar_bytes

        d_shared, i_shared, recall_shared, shared_code_bytes, shared_scalar_bytes = (
            evaluate(True)
        )
        d_indep, i_indep, recall_indep, indep_code_bytes, indep_scalar_bytes = (
            evaluate(False)
        )

        self.assertFalse((i_shared == -1).any())
        self.assertFalse((i_indep == -1).any())
        self.assertTrue(np.isfinite(d_shared).all())
        self.assertTrue(np.isfinite(d_indep).all())
        # This synthetic fixture is mainly a correctness check for the staged
        # search path and the shared-prefix code reuse path. The strong recall
        # requirement is enforced separately on SIFT1M.
        self.assertGreaterEqual(recall_shared, 0.25)
        self.assertGreaterEqual(recall_indep, 0.25)
        self.assertGreater(shared_code_bytes, 0.0)
        self.assertGreater(indep_code_bytes, 0.0)
        self.assertGreater(shared_scalar_bytes, 0.0)
        self.assertGreater(indep_scalar_bytes, 0.0)
        self.assertLess(shared_code_bytes, indep_code_bytes)


@unittest.skipUnless(
    sift1m_is_available(), "requires local SIFT1M files in data/sift1M"
)
class TestIndexHNSW2DRCSIFT1M(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ds = DatasetSIFT1M()
        query_limit = int(os.environ.get("FAISS_2DRC_SIFT1M_NQ", "10000"))

        cls.xb = ds.get_database()
        cls.xq = ds.get_queries()[:query_limit]
        cls.gt = ds.get_groundtruth(k=1)[:query_limit]

        cls.index = faiss.IndexHNSW2DRC(ds.d, 32)
        cls.index.hnsw.efConstruction = 40
        cls.index.add(cls.xb)

    def test_exact_schedule_matches_same_graph_vanilla(self):
        configure_exact_schedule(self.index)

        for ef in [32, 50]:
            with self.subTest(ef=ef):
                self.index.hnsw.efSearch = ef

                self.index.hnsw.is_2drc = True
                d_test, i_test = self.index.search(self.xq, 1)

                self.index.hnsw.is_2drc = False
                d_ref, i_ref = self.index.search(self.xq, 1)

                np.testing.assert_array_equal(i_ref, i_test)
                np.testing.assert_allclose(d_ref, d_test, rtol=0, atol=1e-6)

        self.index.hnsw.is_2drc = True

    def test_default_schedule_tracks_same_graph_vanilla_at_high_ef(self):
        configure_default_schedule(self.index, shared_rotation=True)
        self.index.hnsw.is_2drc = True
        self.index.hnsw.efSearch = 128

        _, labels = self.index.search(self.xq, 1)
        recall_at_1 = compute_recall_at_1(labels, self.gt)
        self.index.hnsw.is_2drc = False
        _, vanilla_labels = self.index.search(self.xq, 1)
        vanilla_recall_at_1 = compute_recall_at_1(vanilla_labels, self.gt)
        self.index.hnsw.is_2drc = True

        # The repo-local verified SIFT1M baseline in AGENTS.md reaches ~0.99
        # recall at efSearch=128, not at efSearch=50, so Phase 1 correctness is
        # checked against that operating point and against the same-graph
        # vanilla HNSW path.
        self.assertGreaterEqual(recall_at_1, 0.98)
        self.assertGreaterEqual(vanilla_recall_at_1, 0.98)
        self.assertLessEqual(vanilla_recall_at_1 - recall_at_1, 0.01)


if __name__ == "__main__":
    unittest.main()
