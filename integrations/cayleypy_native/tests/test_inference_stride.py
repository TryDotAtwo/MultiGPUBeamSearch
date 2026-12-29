"""Parent staging limits at the public calibration boundary, without CUDA."""
from types import SimpleNamespace as NS
import unittest

from multigpubeamsearch.inference_domain import UINT32_MAX, probe_domain
from multigpubeamsearch.options import NativeOptions


class StateStrideTest(unittest.TestCase):
    def domain(self, graph, **metadata):
        device = NS(total_memory=1 << 40, multi_processor_count=1,
                    max_threads_per_multi_processor=1)
        model = NS(backend='mlp', manifest={'output_dim': 1})
        return probe_domain(graph, model, NS(build_metadata=metadata), NativeOptions(),
                            (0,), hardware=[device])

    def test_fallback_reserves_final_response_before_alignment(self):
        for logical, stride in ((12, 16), (13, 32), (16, 32), (17, 32)):
            for graph in (NS(state_len=logical, move_count=1),
                          NS(start=tuple(range(logical)), move_count=1)):
                with self.subTest(logical=logical, graph=graph):
                    bounds = self.domain(graph)['bounds']
                    last = bounds['host_staging']
                    self.assertLessEqual(last * stride, UINT32_MAX)
                    self.assertGreater((last + 1) * stride, UINT32_MAX)
                    self.assertEqual(bounds['rank_0_storage'], (1 << 40) // (stride + 2 * 32))

    def test_wider_native_shape_and_legacy_storage_metadata(self):
        graph = NS(state_len=29, move_count=1)
        for shape in ({'alignment': 32}, {'storage_len': 64}):
            self.assertEqual(self.domain(graph, shape=shape)['bounds']['host_staging'],
                             UINT32_MAX // 64)
        with self.assertRaises(ValueError):
            self.domain(graph, shape={'alignment': 0})
