!pip install scikit-image --quiet

import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.feature import canny
from skimage import segmentation, filters
from skimage.color import rgb2gray, label2rgb
import scipy.ndimage as nd
from skimage.io import imread
from google.colab.patches import cv2_imshow
from google.colab import files

# -------------------------------
# Step 1: Upload Image
# -------------------------------
uploaded = files.upload()
image_path = list(uploaded.keys())[0]
image = cv2.imread(image_path)
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
image_gray = rgb2gray(image_rgb)

# -------------------------------
# Step 2: Canny Edge Detection
# -------------------------------
edges = canny(image_gray, sigma=2)
edges_uint8 = (edges * 255).astype(np.uint8)
print("Canny Edges:")
cv2_imshow(edges_uint8)

# -------------------------------
# Step 3: Fill Regions
# -------------------------------
fill_im = nd.binary_fill_holes(edges)
fill_uint8 = (fill_im * 255).astype(np.uint8)
print("Filled Regions:")
cv2_imshow(fill_uint8)

# -------------------------------
# Step 4: Elevation Map
# -------------------------------
elevation_map = filters.sobel(image_gray)
elevation_uint8 = (elevation_map * 255).astype(np.uint8)
print("Elevation Map:")
cv2_imshow(elevation_uint8)

# -------------------------------
# Step 5: Markers for Watershed
# -------------------------------
markers = np.zeros_like(image_gray, dtype=np.int32)
markers[image_gray < 30/255] = 1
markers[image_gray > 150/255] = 2
markers_display = (markers.astype(np.float32) / markers.max() * 255).astype(np.uint8)
print("Markers:")
cv2_imshow(markers_display)

# -------------------------------
# Step 6: Watershed Segmentation
# -------------------------------
segments = segmentation.watershed(elevation_map, markers)
segments_display = (segments.astype(np.float32) / segments.max() * 255).astype(np.uint8)
print("Watershed Segmentation:")
cv2_imshow(segments_display)

# -------------------------------
# Step 7: Fill Holes & Label
# -------------------------------
segments_filled = nd.binary_fill_holes(segments > 1)
label_rock, _ = nd.label(segments_filled)
image_label_overlay = label2rgb(label_rock, image=image_rgb, bg_label=0)
overlay_bgr = cv2.cvtColor((image_label_overlay * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

print("Overlay with Labels:")
cv2_imshow(overlay_bgr)

# -------------------------------
# Step 8: Final Comparison in One Figure
# -------------------------------
plt.figure(figsize=(15, 8))

plt.subplot(2, 3, 1)
plt.title('Original')
plt.imshow(image_rgb)

plt.subplot(2, 3, 2)
plt.title('Edges')
plt.imshow(edges, cmap='gray')

plt.subplot(2, 3, 3)
plt.title('Filled Regions')
plt.imshow(fill_im, cmap='gray')

plt.subplot(2, 3, 4)
plt.title('Elevation Map')
plt.imshow(elevation_map, cmap='gray')

plt.subplot(2, 3, 5)
plt.title('Watershed Segmentation')
plt.imshow(segments, cmap='nipy_spectral')

plt.subplot(2, 3, 6)
plt.title('Overlay with Labels')
plt.imshow(image_label_overlay)

plt.tight_layout()
plt.show()
