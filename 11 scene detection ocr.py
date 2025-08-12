# STEP 1: Install required packages
!apt install tesseract-ocr -y
!pip install opencv-python pytesseract

import pytesseract
import cv2
import numpy as np
import matplotlib.pyplot as plt
from google.colab import files

# STEP 2: Upload an image
uploaded = files.upload()
image_path = list(uploaded.keys())[0]

# STEP 3: Read uploaded image
image = cv2.imread(image_path)

# STEP 4: OCR processing
def extract_text_from_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    # Apply Otsu's threshold to make text clearer
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text = pytesseract.image_to_string(thresh)
    return text, image

# STEP 5: Run OCR on uploaded image
text, display_image = extract_text_from_image(image)

# STEP 6: Display image and result
plt.imshow(cv2.cvtColor(display_image, cv2.COLOR_BGR2RGB))
plt.axis('off')
plt.title("Uploaded Image for OCR")
plt.show()

print("📄 Extracted Text:")
print("-" * 40)
print(text.strip())
print("-" * 40)