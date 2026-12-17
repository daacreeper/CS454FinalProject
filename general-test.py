import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import cv2 as cv
import glob
import os


def gaussian_hp(img):

    D0 = 50

    img_array = np.array(img, dtype=float)

    # zero-, mirror- or replicate-pad it to form fp(x,y) with size PxQ, for P=2M and Q=2N;
    M, N = img.shape

    Q = N*2
    P = M*2

    padded_img = np.pad(img, ((0, M), (0, N)))

    #Multiply fp(x,y) by (-1) to center the Fourier transform
    x, y = np.indices((P, Q))
    center = (-1)**(x+y)
    centered_img = padded_img * center

    #Compute DFT

    F = np.fft.fft2(centered_img)

    # Construct a real, symmetric filter transfer function, H(u,v), of size PxQ with center at (P/2, Q/2)

    D = np.sqrt((x - P/2)**2 + (y - Q/2)**2)

    H = 1 - np.exp(-(D**2) / (2*D0**2))

    # Form the product G(u,v)=H(u,v)F(u,v) using element-wise multiplication;

    G = H * F

    # Obtain the filtered image of size PxQ by computing IDFT of G(u,v):

    idft_g = np.fft.ifft2(G).real
    filtered_w_buff = idft_g * center

    # Obtain the final filtered result g(x,y) of the same size as the input image,
    # by extracting the MxN regions from the top, left quadrant of gp(x,y).

    filtered_img = filtered_w_buff[:M, :N]
    
    return filtered_img


""" A function implementing Otsu's method"""
def otsus_method(img):

    if img.ndim != 2 or img.dtype != np.uint8 or img.size == 0:
        raise ValueError("Expected a nonempty 8-bit grayscale image.")

    levels = np.arange(256, dtype=np.float64)
    counts = np.bincount(img.ravel(), minlength=256)
    probabilities = counts / img.size

    # P1[k]: fraction of pixels with intensity <= k.
    cumulative_counts = np.cumsum(counts)
    P1 = cumulative_counts / img.size

    # m[k]: cumulative intensity-weighted probability.
    # Use the actual intensity of each histogram bin.
    m = np.cumsum(levels * probabilities)
    mG = m[-1]

    # A valid threshold must leave at least one pixel in each class.
    valid = (cumulative_counts > 0) & (cumulative_counts < img.size)

    if not np.any(valid):
        return int(img.flat[0]) # Constant image: no two-class split exists.

    variance = np.full(256, -np.inf)
    variance[valid] = (
        (mG * P1[valid] - m[valid]) ** 2
        / (P1[valid] * (1.0 - P1[valid]))
    )

    return int(np.argmax(variance))

def edge_analysis(gNH, gNL):
    rows, cols = gNH.shape
    res = np.zeros((rows, cols), dtype=np.uint8)
    res[gNH > 0] = 255
    stack = list(np.argwhere(gNH > 0))

    while stack:
        i, j = stack.pop()
        for y in range(max(i-1, 0), min(i+2, rows)):
            for x in range(max(j-1, 0), min(j+2, cols)):
                if gNL[y, x] and res[y, x] == 0:
                    res[y, x] = 255
                    stack.append((y, x))
    return res


def sobel(img):

    # Horizotal kernel
    Gy = np.array([
        [-1, -2, -1],
        [0, 0, 0],
        [1, 2, 1]
    ])

    # Vertical kernel
    Gx = np.array([
        [-1, 0, 1],
        [-2, 0, 2],
        [-1, 0, 1]
    ])

    rows, cols = np.shape(img)
    krow, kcol = np.shape(Gx) # both same size so just need one
    xresult = np.zeros((rows, cols))
    yresult = np.zeros((rows, cols))

    padding = krow // 2

    pad_img = np.pad(img, padding, mode='edge')
    # Walk kernels over whole image
    for i in range(rows):
        for j in range(cols):
            region = pad_img[
                    i:i+krow,
                    j:j+kcol
            ]

            xresult[i, j] = np.sum(region * Gx)
            yresult[i, j] = np.sum(region * Gy)
    return xresult, yresult

def nonmaximalsuppresion(mag, alpha):
    rows, cols = mag.shape
    nms = np.zeros((rows, cols))

    for i in range(1, rows-1):
        for j in range(1, cols-1):
            angle = alpha[i, j]
            if angle < 22.5 or angle >= 157.5:
                q, r = mag[i, j+1], mag[i, j-1]
            elif angle < 67.5:
                q, r = mag[i+1, j+1], mag[i-1, j-1]
            elif angle < 112.5:
                q, r = mag[i+1, j], mag[i-1, j]
            else:
                q, r = mag[i+1, j-1], mag[i-1, j+1]

           # Keep pixel only if it is a local maximum
            if mag[i, j] >= q and mag[i, j] >= r:
                nms[i, j] = mag[i, j]
    return nms

def cannyedgedetector(img):
    xresult, yresult = sobel(img)
    mag = np.sqrt(xresult ** 2 + yresult ** 2)
    if mag.max() != 0:
        mag = (255 * mag / mag.max()).astype(np.uint8)

    alpha = np.arctan2(yresult, xresult) * (180 / np.pi)
    alpha = (alpha + 180) % 180

    nms = nonmaximalsuppresion(mag, alpha)
    nms8bit = nms.astype(np.uint8)
    TH = otsus_method(nms8bit)
    TL = 0.5 * TH

    gNH = nms >= TH
    gNL = (nms >= TL) & (nms < TH)

    return edge_analysis(gNH, gNL)


# Load Image

img = cv.imread('cars/general/161_6106.JPG', cv.IMREAD_GRAYSCALE)

# Preprocessing

blurred = cv.GaussianBlur(img, (0, 0), 5)

# Canny Edge Detection

canny = cannyedgedetector(blurred)

# Local Otsu Thresholding

threshold = otsus_method(img)
binary_image = (img > threshold).astype(np.uint8) * 255

# Morphological Opening

kernel = np.array([
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 1, 1, 1, 1]
], dtype=np.uint8)

mask = cv.morphologyEx(binary_image, cv.MORPH_CLOSE, kernel)

# Gaussian High Pass Filter

hp_filtered_img = gaussian_hp(img)
hp8bit = hp_filtered_img.astype(np.uint8)

# Combine Two Filters 

combined = cv.bitwise_or(hp8bit, canny)
"""
def process_img(img):

    # Preprocessing

    blurred = cv.GaussianBlur(img, (0, 0), 5)

    # Canny Edge Detection
   
    canny = cannyedgedetector(blurred)

    # Local Otsu Thresholding
   
    threshold = otsus_method(img)
    binary_image = (img > threshold).astype(np.uint8) * 255

    # Morphological Opening
   
    kernel = np.array([
        [1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1],
        [1, 1, 1, 1, 1, 1, 1]
    ], dtype=np.uint8)

    mask = cv.morphologyEx(binary_image, cv.MORPH_CLOSE, kernel)

    # Gaussian High Pass Filter

    hp_filtered_img = gaussian_hp(img)
    hp8bit = hp_filtered_img.astype(np.uint8)

    # Combine Two Filters 
   
    combined = cv.bitwise_or(hp8bit, canny)
 
    # Save Results

    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    axes[0, 0].imshow(img, cmap='gray')
    axes[0, 0].set_title("Original Image")
    axes[0, 1].imshow(canny, cmap='gray')
    axes[0, 1].set_title("Edge Detected Image")
    axes[0, 2].imshow(mask, cmap='gray')
    axes[0, 2].set_title("Filled in Regions")
    axes[1, 0].imshow(hp_filtered_img, cmap='gray')
    axes[1, 0].set_title("High Pass Filtered Image")
    axes[1, 1].imshow(combined, cmap='gray')
    axes[1, 1].set_title("Combined Image")

    # Hide unused subplot
    axes[1, 2].axis('off')

    for ax in axes.flat:
        ax.axis('off')


    #plt.show()

    # Save image if neccesary
    #plt.savefig("test.png")
    return fig



# Display Results

image_paths = glob.glob("cars/general/*.JPG")

# Process each image
for image_path in image_paths:

    # Load image
    img = cv.imread(image_path, cv.IMREAD_GRAYSCALE)

    if img is None:
        print("Could not load:", image_path)
        continue

    processed = process_img(img)

    filename = os.path.basename(image_path)
    processed.savefig(f"cars/general_processed/{filename[:-4]}_results.JPG",        
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(processed)
"""

plt.subplot(2, 3, 1)
plt.imshow(img, cmap='gray')
plt.axis('off')
plt.title("Original Image")
plt.subplot(2, 3, 2)
plt.imshow(canny, cmap='gray')
plt.axis('off')
plt.title("Edge Detected Image")
plt.subplot(2, 3, 3)
plt.imshow(mask, cmap='gray')
plt.axis('off')
plt.title("Filled in Regions")
# Test to try and get bottom of bumper
plt.subplot(2, 3, 4)
plt.imshow(hp_filtered_img, cmap='gray')
plt.axis('off')
plt.title("High Pass Filtered Image")
plt.subplot(2, 3, 5)
plt.imshow(combined, cmap='gray')
plt.axis('off')
plt.title("Combined Image")

plt.savefig('test.png')
plt.show()
