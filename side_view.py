from pathlib import Path
import numpy as np
import cv2


# Lecture 6: multiply each neighborhood by the filter weights and add.
def spatial_filter(image, kernel):
    size = len(kernel)
    h, w = image.shape
    padded = np.pad(image, size // 2, mode="edge") # Adds extra pixels around the image boundaries by repeating the closest border pixels.
    result = np.zeros((h, w)) # Creates an empty image filled with zeros to store the filtering results.
    for i in range(size):
        for j in range(size):
            result += kernel[i, j] * padded[i:i+h, j:j+w]
    return result


# Lecture 11, slide 37: find the threshold with greatest between-class variance.
def otsus_method(img): # otsu applied to image to distinguish pixels that are similar to the sampled car color from pixels that are different
# makes sure input is valid b4 performing calculations
    if img.ndim != 2 or img.dtype != np.uint8 or img.size == 0:# checks whether input has two dimensions
        raise ValueError("Expected a nonempty 8-bit grayscale image.") # stops if input is invalid 

    levels = np.arange(256, dtype=np.float64) # creates all possible 8 bit intensity levels
    counts = np.bincount(img.ravel(), minlength=256) # counts how frequently each intensity occurs, img.ravel converts 2 dimension image into 1 dimensional array and minlength ensures every possible intensity level is represented
    probabilities = counts / img.size # calculates the normalized histogram

    # calculate cumlative probabilities
    cumulative_counts = np.cumsum(counts) # calculates a running total, ex 2,3,4,1, is 2,5,9,10, dovide by 10
    P1 = cumulative_counts / img.size

    # calculating the means
    m = np.cumsum(levels * probabilities) # intensity * probability
    mG = m[-1] # last value of cumlative intensity weighted probability 

    # A valid threshold must leave at least one pixel in each class, otherwise it woulf cause division by 0, tgen image has constant intensity
    valid = (cumulative_counts > 0) & (cumulative_counts < img.size)

    if not np.any(valid):
        return int(img.flat[0]) # Constant image: no two-class split exists.

    variance = np.full(256, -np.inf) # 256 positions initialized to negative infinity, prevents invalid thresholds from being selected
    variance[valid] = (
        (mG * P1[valid] - m[valid]) ** 2
        / (P1[valid] * (1.0 - P1[valid]))
    ) ## formula 

    return int(np.argmax(variance)) # returns index from lists containing largest variance (number)


# Lecture 11, slides 19-21: Canny after Gaussian smoothing.
def canny(blur):
    sobel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    gx = spatial_filter(blur, sobel)
    gy = spatial_filter(blur, sobel.T)
    magnitude = np.sqrt(gx**2 + gy**2)
    angle = np.degrees(np.arctan2(gy, gx)) % 180

    # Thin edges by comparing the two neighbors along the gradient.
    thin = np.zeros_like(magnitude)
    h, w = blur.shape
    for y in range(1, h-1):
        for x in range(1, w-1):
            a = angle[y, x]
            if a < 22.5 or a >= 157.5:
                dy, dx = 0, 1
            else:
                if a < 67.5:
                    dy, dx = 1, 1
                else:
                    if a < 112.5:
                        dy, dx = 1, 0
                    else:
                        dy, dx = 1, -1
            m = magnitude[y, x]
            if m >= magnitude[y-dy, x-dx] and m >= magnitude[y+dy, x+dx]:
                thin[y, x] = m

    # Keep strong edges and follow connected weak edges in all 8 directions.
    edges = thin >= 100
    stack = list(zip(*np.where(edges)))
    while stack:
        y, x = stack.pop()
        for i in range(y-1, y+2):
            for j in range(x-1, x+2):
                if thin[i, j] >= 40 and not edges[i, j]:
                    edges[i, j] = True
                    stack.append((i, j))
    return edges


def outline_car(image):
    # Half-size copy of the 640 x 480 photos. Average the color channels.
    small = image[::2, ::2].copy()
    gray = small.mean(axis=2)

    # Gaussian weights, sigma 1.2. Original minus blur gives high-pass detail.
    y, x = np.mgrid[-2:3, -2:3]
    kernel = np.exp(-(x**2 + y**2) / (2 * 1.2**2))
    blur = spatial_filter(gray, kernel / kernel.sum())
    high = gray - blur
    edges = canny(blur)

    # Lecture 12, slide 29: use a color sample near the door.
    h, w = gray.shape
    color = small.astype(float)
    door = color[9*h//16, w//2]
    distance = np.sqrt(np.mean((color - door)**2, axis=2)).astype(np.uint8)
    threshold = otsus_method(distance)
    otsu_mask = distance <= threshold
    mask = otsu_mask.copy()

    # Lecture 5: include the wheel area and exclude outer margins.
    mask[5*h//8:4*h//5, w//12:11*w//12] = True
    region = np.zeros_like(mask)
    region[3*h//10:4*h//5, w//16:15*w//16] = True
    result = small.copy()
    result[edges & mask & region] = (0, 255, 0)

    # Offset signed detail for display only. Zero appears gray.
    return gray, blur, edges*255, high+128, otsu_mask*255, result


# OpenCV is used only for file input/output, display and panel labels.
def display_steps(image):
    titles = ["Original", "Gaussian blur", "Canny edges",
              "High-pass detail", "Otsu color mask", "Selected car edges"]
    panels = []
    for picture, title in zip(outline_car(image), titles):
        picture = np.clip(picture, 0, 255).astype(np.uint8)
        if picture.ndim == 2:
            picture = np.stack([picture]*3, axis=2)
        label = np.full((36, picture.shape[1], 3), 255, np.uint8)
        cv2.putText(label, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 0, 0), 1, cv2.LINE_AA)
        panels.append(np.vstack((label, picture)))
    return np.vstack((np.hstack(panels[:3]), np.hstack(panels[3:])))


if __name__ == "__main__":
    folder = Path(__file__).parent
    name = input("Enter the car image name: ").strip()
    photo = folder / "cars" / "side view" / Path(name).name
    image = cv2.imread(str(photo)) if photo.is_file() else None
    if image is None:
        print("Image not found.")
    else:
        comparison = display_steps(image)
        output = folder / "otsu_results"
        output.mkdir(exist_ok=True)
        if cv2.imwrite(str(output / (photo.stem + ".png")), comparison):
            print("Saved", photo.stem + ".png")
        cv2.imshow("Side View", comparison)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
