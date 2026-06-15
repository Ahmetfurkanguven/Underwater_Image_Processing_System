import os
import unittest
import cv2
import numpy as np
import sys

# Add src to Python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

from data.dataset_loader import DatasetLoader, resize_with_pad

class TestDatasetLoader(unittest.TestCase):
    def setUp(self):
        # Create dummy directories and images for testing
        self.test_dir = os.path.join(os.path.dirname(__file__), 'dummy_data')
        self.raw_dir = os.path.join(self.test_dir, 'raw')
        self.ref_dir = os.path.join(self.test_dir, 'ref')
        
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.ref_dir, exist_ok=True)
        
        # Create dummy images
        self.img1 = np.zeros((100, 200, 3), dtype=np.uint8)
        self.img1[:] = (255, 0, 0) # Blue
        
        self.img2 = np.zeros((300, 150, 3), dtype=np.uint8)
        self.img2[:] = (0, 255, 0) # Green
        
        cv2.imwrite(os.path.join(self.raw_dir, 'img1.png'), self.img1)
        cv2.imwrite(os.path.join(self.raw_dir, 'img2.jpg'), self.img2)
        
        cv2.imwrite(os.path.join(self.ref_dir, 'img1.png'), self.img1)
        cv2.imwrite(os.path.join(self.ref_dir, 'img2.jpg'), self.img2)
        
    def tearDown(self):
        # Clean up
        for f in os.listdir(self.raw_dir):
            os.remove(os.path.join(self.raw_dir, f))
        for f in os.listdir(self.ref_dir):
            os.remove(os.path.join(self.ref_dir, f))
        os.rmdir(self.raw_dir)
        os.rmdir(self.ref_dir)
        os.rmdir(self.test_dir)

    def test_resize_with_pad(self):
        # Wide image
        padded1 = resize_with_pad(self.img1, (256, 256))
        self.assertEqual(padded1.shape, (256, 256, 3))
        # Check padding on top and bottom
        self.assertTrue(np.all(padded1[0, :, :] == 0))
        self.assertTrue(np.all(padded1[-1, :, :] == 0))
        
        # Tall image
        padded2 = resize_with_pad(self.img2, (256, 256))
        self.assertEqual(padded2.shape, (256, 256, 3))
        # Check padding on left and right
        self.assertTrue(np.all(padded2[:, 0, :] == 0))
        self.assertTrue(np.all(padded2[:, -1, :] == 0))

    def test_dataset_loader(self):
        loader = DatasetLoader(self.raw_dir, self.ref_dir, target_size=(256, 256))
        self.assertEqual(len(loader), 2)
        
        raw_img, ref_img, name = loader[0]
        self.assertEqual(raw_img.shape, (256, 256, 3))
        self.assertEqual(ref_img.shape, (256, 256, 3))
        self.assertEqual(name, 'img1.png')

if __name__ == '__main__':
    unittest.main()
