"""Fixed native-32x32 blur -> JPEG pipeline; no resizing or training."""
from io import BytesIO
import numpy as np
from PIL import Image, ImageFilter
from optical_blurs import apply_blur

BLURS = ([dict(name=f'blur_r{r}',family='gaussian',strength=r) for r in [.5,1.,1.5]] +
         [dict(name=f'motion_l5_a{a}',family='motion',strength=5,angle=a) for a in [0,45,90]] +
         [dict(name=f'defocus_r{r}',family='defocus',strength=r) for r in [1,2,3]])
QUALITIES = [70,50]


def blur_batch(images,condition):
    values=np.asarray(images)
    if condition['family']!='gaussian':return apply_blur(values,condition)
    return np.stack([np.asarray(Image.fromarray(p.transpose(1,2,0)).filter(ImageFilter.GaussianBlur(condition['strength']))).transpose(2,0,1) for p in values])


def jpeg_batch(images,quality):
    output=[]
    for p in np.asarray(images):
        with BytesIO() as buffer:
            Image.fromarray(p.transpose(1,2,0)).save(buffer,format='JPEG',quality=int(quality),subsampling=2,optimize=False,progressive=False)
            buffer.seek(0)
            with Image.open(buffer) as decoded:
                output.append(np.asarray(decoded.convert('RGB')).transpose(2,0,1))
    return np.stack(output)


def combined(images,condition,quality):
    return jpeg_batch(blur_batch(images,condition),quality)
