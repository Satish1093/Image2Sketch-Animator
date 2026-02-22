import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# -------- READ IMAGE --------
image = cv2.imread("shivaji.jpg")
if image is None:
    print("Image not found!")
    exit()

# -------- RESIZE IMAGE --------
image = cv2.resize(image, (400, 450))

# -------- PREPROCESSING --------
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray = cv2.GaussianBlur(gray, (5, 5), 0)

# -------- EDGE DETECTION --------
edges = cv2.Canny(gray, 100, 200)

# -------- GET EDGE COORDINATES --------
y_coords, x_coords = np.where(edges == 255)

# -------- MATPLOTLIB SETUP --------
fig, ax = plt.subplots(figsize=(6, 7))
fig.patch.set_facecolor("#080808")
ax.set_facecolor("#E97B0C")

ax.set_xlim(0, 400)
ax.set_ylim(450, 0)
ax.axis('off')

# Empty scatter plot

scatter = ax.scatter([], [], s=3, c='orange')

# -------- UPDATE FUNCTION --------
def update(frame):
    scatter.set_offsets(
        np.column_stack((x_coords[:frame], y_coords[:frame]))
    )
    return scatter,

# -------- ANIMATION --------
ani = FuncAnimation(
    fig,
    update,
    frames=len(x_coords),
    interval=0.1,
    repeat=False
)

plt.show()


