from pathlib import Path
import cv2
import numpy as np

# Apply the filter weights to neighboring pixels.
def spatial_filter(image, kernel):
    h, w = image.shape
    pad = np.pad(image, len(kernel)//2, mode="edge")
    result = np.zeros((h, w))
    for i, row in enumerate(kernel):
        for j, weight in enumerate(row):
            result += weight * pad[i:i+h, j:j+w]
    return result

# Otsu chooses the threshold that best separates the two classes.
def otsu(image):
    counts = np.bincount(image.ravel(), minlength=256)
    p = np.cumsum(counts) / image.size
    m = np.cumsum(np.arange(256) * counts) / image.size
    variance = np.zeros(256)
    for k in range(256):
        if 0 < p[k] < 1:
            variance[k] = (m[-1]*p[k] - m[k])**2 / (p[k]*(1-p[k]))
    return np.argmax(variance) if variance.max() else image[0, 0]

def canny(blur):
    # Sobel gradients
    kernel = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    gx = spatial_filter(blur, kernel)
    gy = spatial_filter(blur, kernel.T)
    mag = np.sqrt(gx**2 + gy**2)
    angle = np.degrees(np.arctan2(gy, gx)) % 180

    # Keep local maxima along the gradient.
    directions = [(0, 1), (1, 1), (1, 0), (1, -1)]
    thin = np.zeros_like(mag)
    h, w = blur.shape
    for y in range(1, h-1):
        for x in range(1, w-1):
            direction = int((angle[y, x] + 22.5) / 45) % 4
            dy, dx = directions[direction]
            if mag[y, x] >= max(mag[y-dy, x-dx], mag[y+dy, x+dx]):
                thin[y, x] = mag[y, x]

    # Follow weak edges connected to strong ones.
    edges = thin >= 100
    stack = list(np.argwhere(edges))
    while stack:
        y, x = stack.pop()
        for i in range(y-1, y+2):
            for j in range(x-1, x+2):
                if thin[i, j] >= 40 and not edges[i, j]:
                    edges[i, j] = True
                    stack.append((i, j))
    return edges

# Reducing image size
def outline_car(image):
    original = image[::2, ::2]
    gray = original.mean(axis=2)
    y, x = np.mgrid[-2:3, -2:3]
    kernel = np.exp(-(x**2 + y**2) / (2 * 1.2**2))
    blur = spatial_filter(gray, kernel / kernel.sum())
    intensity = blur.astype(np.uint8)
    regions = intensity > otsu(intensity)

    # Place the three images and their titles in one window.
    h, w = gray.shape
    view = np.full((h+32, 3*w, 3), 255, np.uint8)
    view[32:, :w] = original
    view[32:, w:2*w] = canny(blur)[:, :, None] * 255
    view[32:, 2*w:] = regions[:, :, None] * 255
    for i, title in enumerate(["Original Image", "Canny Edges", "Otsu Segmentation"]):
        cv2.putText(view, title, (i*w+10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 1, cv2.LINE_AA)
    return view

if __name__ == "__main__":
    folder = Path(__file__).parent
    name = input("Enter the car image name: ").strip()
    photo = folder / "cars" / "side view" / Path(name).name
    image = cv2.imread(str(photo)) if photo.is_file() else None
    if image is None:
        raise SystemExit("Image not found.")
    
    result = outline_car(image)
    output = folder / "compact_results"
    output.mkdir(exist_ok=True)
    if cv2.imwrite(str(output / (photo.stem + ".png")), result):
        print("Saved", photo.stem + ".png")
    cv2.imshow("Side View", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
