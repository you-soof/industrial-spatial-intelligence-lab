import tempfile
from pathlib import Path
import unittest
from spatial_lab.colmap_pipeline import model_metrics, cpu_flag, run

class ColmapTests(unittest.TestCase):
    def test_text_metrics_including_empty_observations(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)
            (path/"images.txt").write_text("# header\n1 1 0 0 0 0 0 0 1 a.jpg\n10 20 1\n2 1 0 0 0 0 0 0 1 image name.jpg\n\n")
            (path/"points3D.txt").write_text("# header\n1 0 0 2 255 255 255 0.4 1 0 2 0\n2 1 0 3 255 255 255 0.8 1 1 2 1\n")
            result=model_metrics(path)
            self.assertEqual(result["registered_images"],2)
            self.assertEqual(result["registered_image_names"],["a.jpg","image name.jpg"])
            self.assertEqual(result["points_3d"],2)
            self.assertAlmostEqual(result["median_point_reprojection_error_px"],0.6)
    def test_flag_names(self):
        self.assertEqual(cpu_flag("--SiftExtraction.use_gpu",("--FeatureExtraction.use_gpu","--SiftExtraction.use_gpu")),"--SiftExtraction.use_gpu")
        with self.assertRaises(RuntimeError):
            cpu_flag("unknown",("--foo",))
    def test_missing_image_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                run(Path(temp)/"missing",Path(temp)/"out")

if __name__=="__main__":
    unittest.main()
