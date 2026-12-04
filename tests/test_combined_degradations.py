from pathlib import Path
import sys
import unittest
from io import BytesIO
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from PIL import Image,ImageFilter
from combined_degradations import BLURS,combined,blur_batch,jpeg_batch


class CombinedTests(unittest.TestCase):
    def test_gaussian_then_jpeg_matches_direct_pillow_and_order_matters(self):
        values=np.random.default_rng(17).integers(0,256,(2,3,32,32),dtype=np.uint8)
        b=BLURS[1]
        actual=combined(values,b,50)
        expected=[]
        for p in values:
            blurred=Image.fromarray(p.transpose(1,2,0)).filter(ImageFilter.GaussianBlur(1.))
            with BytesIO() as buffer:
                blurred.save(buffer,format='JPEG',quality=50,subsampling=2,optimize=False,progressive=False)
                buffer.seek(0)
                with Image.open(buffer) as decoded:expected.append(np.asarray(decoded.convert('RGB')).transpose(2,0,1))
        np.testing.assert_array_equal(actual,np.stack(expected))
        self.assertFalse(np.array_equal(actual,blur_batch(jpeg_batch(values,50),b)))

    def test_every_blur_family_keeps_shape_dtype_and_is_deterministic(self):
        values=np.random.default_rng(42).integers(0,256,(2,3,32,32),dtype=np.uint8)
        original=values.copy()
        for b in BLURS:
            with self.subTest(blur=b['name']):
                a=combined(values,b,70)
                self.assertEqual(a.shape,values.shape)
                self.assertEqual(a.dtype,np.uint8)
                np.testing.assert_array_equal(a,combined(values,b,70))
        np.testing.assert_array_equal(values,original)
