import os
from source.segment import init_sam, segment_image


# Segment literature reference images
sam_model = init_sam()
f = os.path.join("data", "images", "laura", "50_50_raw_cut.png")
segment_image(f, sam_model)