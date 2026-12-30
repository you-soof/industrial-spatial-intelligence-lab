import unittest
import numpy as np
from spatial_lab.benchmark import run_case, scene
from spatial_lab.geometry import essential_matrix, normalize_pixels, recover_pose, project

class GeometryTests(unittest.TestCase):
    def test_exact_pose_and_triangulation(self):
        X,K,R,t,a,b = scene()
        an,bn = normalize_pixels(a,K),normalize_pixels(b,K)
        E = essential_matrix(an,bn)
        pose = recover_pose(E,an,bn)
        self.assertTrue(np.all(pose.positive))
        np.testing.assert_allclose(pose.R,R,atol=1e-9)
        np.testing.assert_allclose(pose.t,t/np.linalg.norm(t),atol=1e-9)
        np.testing.assert_allclose(pose.points*np.linalg.norm(t),X,atol=1e-8)

    def test_noisy_and_outlier_case(self):
        result,*_=run_case(0.5,0.2,42)
        self.assertGreater(result["precision"],0.96)
        self.assertGreater(result["recall"],0.85)
        self.assertLess(result["rotation_error_deg"],2.0)
        self.assertLess(result["translation_direction_error_deg"],5.0)
        self.assertLess(result["reprojection_rmse_px"],2.0)

    def test_degenerate_points(self):
        with self.assertRaises(ValueError):
            essential_matrix(np.zeros((8, 2)), np.zeros((8, 2)))

    def test_project_identity(self):
        np.testing.assert_allclose(project(np.array([[2.,4.,2.]]),np.eye(3)),[[1,2]])

    def test_invalid_case(self):
        with self.assertRaises(ValueError):
            run_case(-1,0)

if __name__=="__main__":
    unittest.main()
