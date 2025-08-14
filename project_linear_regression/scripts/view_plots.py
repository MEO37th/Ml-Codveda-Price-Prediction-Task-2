import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import os

# Plot paths
plots = [
    ("Volume vs Close Price", "data/processed/scatter_plot.png"),
    ("Actual vs Predicted", "data/processed/predictions_plot.png")
]

# Display all plots
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

for i, (title, path) in enumerate(plots):
    if os.path.exists(path):
        img = mpimg.imread(path)
        axes[i].imshow(img)
        axes[i].set_title(title)
        axes[i].axis('off')
    else:
        axes[i].text(0.5, 0.5, f"Plot not found:\n{path}", ha='center', va='center')
        axes[i].set_title(title)

plt.tight_layout()
plt.show()