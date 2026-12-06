"""Complete the four original visualization tasks. Keep plotting separate from fitting."""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch


CLASS_NAMES = ("setosa", "versicolor", "virginica")
CLASS_COLORS = ("#4477AA", "#EE9933", "#228833")
CLASS_MARKERS = ("o", "^", "s")
FEATURE_LABELS = ("Sepal width (cm)", "Petal length (cm)", "Petal width (cm)")


def _feature_limits(X):
    """Give both 3D views exactly the same bounds in the original units."""
    padding = np.maximum(np.ptp(X, axis=0) * 0.08, 0.1)
    return np.column_stack((X.min(axis=0) - padding, X.max(axis=0) + padding))


def _setup_3d(ax, X):
    limits = _feature_limits(X)
    ax.set(xlabel=FEATURE_LABELS[0], ylabel=FEATURE_LABELS[1],
           zlabel=FEATURE_LABELS[2], xlim=limits[0], ylim=limits[1],
           zlim=limits[2])
    ax.view_init(elev=23, azim=-55)
    ax.set_box_aspect((1.1, 1.5, 1.0))
    ax.tick_params(labelsize=8)
    ax.figure.subplots_adjust(left=0.02, right=0.87, bottom=0.12, top=0.87)


def _scatter_3d(ax, X, y):
    for label in np.unique(y):
        selected = y == label
        ax.scatter(*X[selected].T, c=CLASS_COLORS[label],
                   marker=CLASS_MARKERS[label], s=38, edgecolors="black",
                   linewidths=0.45, depthshade=False, label=CLASS_NAMES[label])


def _boundary_mesh(model, X, resolution=45):
    """Solve w.x + b = 0 for the coordinate with the largest coefficient."""
    if model.coef_.shape != (1, 3) or len(model.classes_) != 2:
        raise ValueError("The decision plane needs a binary linear model with 3 features.")
    weights = model.coef_[0]
    dependent = int(np.argmax(np.abs(weights)))
    if np.isclose(weights[dependent], 0):
        raise ValueError("The model has no nonzero coefficient defining a plane.")
    independent = [index for index in range(3) if index != dependent]
    limits = _feature_limits(X)
    first, second = np.meshgrid(
        np.linspace(*limits[independent[0]], resolution),
        np.linspace(*limits[independent[1]], resolution),
    )
    solved = -(model.intercept_[0] + weights[independent[0]] * first
               + weights[independent[1]] * second) / weights[dependent]
    # Clip the displayed plane to the same feature box as the observations.
    solved = np.where((solved >= limits[dependent, 0])
                      & (solved <= limits[dependent, 1]), solved, np.nan)
    coordinates = [None, None, None]
    coordinates[independent[0]] = first
    coordinates[independent[1]] = second
    coordinates[dependent] = solved
    return coordinates

# Task #1, slides 43–46 — 2D decision regions
# README lecture pages: 15–21. The starter's old slide numbers are retained above.
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    # raise NotImplementedError("TODO A: 2D decision regions")
    """Use one fixed class palette for predictions and measured species."""
    ax.contourf(xx, yy, region, levels=np.arange(4) - 0.5,
                cmap=ListedColormap(CLASS_COLORS), alpha=0.28)
    for label in np.unique(y):
        selected = y == label
        ax.scatter(X[selected, 0], X[selected, 1], c=CLASS_COLORS[label],
                   marker=CLASS_MARKERS[label], s=32, edgecolors="black",
                   linewidths=0.45, label=CLASS_NAMES[label])
    ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
           xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
           title="Background: predicted class | Points: observed species")
    ax.legend(title="Observed species", loc="upper left", fontsize=8)
    return ax


# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    # raise NotImplementedError("TODO B: class probability maps")
    """class_names must follow the fitted model's predict_proba column order."""
    axes = np.asarray(axes, dtype=object).ravel()
    if probabilities.shape != xx.shape + (len(class_names),):
        raise ValueError("Probability shape must be (grid rows, grid columns, classes).")
    if len(axes) != len(class_names):
        raise ValueError("Provide exactly one probability axis per species.")
    for column, (ax, name) in enumerate(zip(axes, class_names)):
        artist = ax.contourf(xx, yy, probabilities[:, :, column],
                             levels=np.linspace(0, 1, 21), cmap="viridis",
                             vmin=0, vmax=1)
        ax.set(xlabel="Petal length (cm)", ylabel="Petal width (cm)",
               xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()),
               title=f"P({name})")
        colorbar = ax.figure.colorbar(artist, ax=ax, ticks=np.linspace(0, 1, 6))
        colorbar.set_label(f"P({name})")
    return axes


# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    # raise NotImplementedError("TODO C: 3D decision boundary")
    # Binary logistic regression has probability 0.5 exactly where w.x + b = 0.
    coordinates = _boundary_mesh(model, X)
    plane_color = "#8899AA"
    ax.plot_surface(*coordinates, color=plane_color, alpha=0.32,
                    linewidth=0, antialiased=True)
    _scatter_3d(ax, X, y)
    _setup_3d(ax, X)
    ax.set_title("Fitted binary model: P(virginica) = 0.5\n"
                 "Geometry fitted on all 100 non-setosa flowers", fontsize=11)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor=plane_color, alpha=0.32))
    labels.append("P(virginica) = 0.5 plane")
    ax.legend(handles, labels, loc="upper left", fontsize=8)
    return ax


# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    # raise NotImplementedError("TODO D: 3D probability view")
    # Read the probability column from classes_ instead of assuming its position.
    columns = np.flatnonzero(model.classes_ == 2)
    if len(columns) != 1:
        raise ValueError("The model must include Iris virginica (class label 2).")
    limits = _feature_limits(X)
    coordinates = np.meshgrid(*(np.linspace(*bounds, 11) for bounds in limits),
                              indexing="ij")
    probes = np.column_stack([coordinate.ravel() for coordinate in coordinates])
    probabilities = model.predict_proba(probes)[:, columns[0]]
    artist = ax.scatter(*probes.T, c=probabilities, cmap="viridis",
                        vmin=0, vmax=1, s=12, alpha=0.22, edgecolors="none",
                        depthshade=False)
    _scatter_3d(ax, X, y)
    _setup_3d(ax, X)
    ax.set_title("P(virginica) on synthetic 3D probes\n"
                 "Geometry fitted on all 100 non-setosa flowers", fontsize=11)
    ax.legend(title="Observed species", loc="upper left", fontsize=8)
    colorbar = ax.figure.colorbar(artist, ax=ax, shrink=0.66, pad=0.12,
                                 ticks=np.linspace(0, 1, 6))
    colorbar.set_label("P(virginica)")
    # Probe transparency improves visibility; keep the color key fully opaque.
    colorbar.solids.set_alpha(1)
    return ax


# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    # raise NotImplementedError("Optional TODO: learning animation")
    """Draw saved standardized weights on a grid displayed in centimeters.

    state is (W, b), with shapes (2, 3) and (3,). grid is a dictionary with
    'raw' probe coordinates and 'standardized' coordinates transformed using
    the scaler fitted ONLY on the supplied training split. Columns use Iris
    labels [0, 1, 2]. No model or scaler is fitted inside plotting functions.
    """
    weights, biases = state
    logits = grid["standardized"] @ weights + biases
    # Stable softmax also works if saved logits have large magnitudes.
    exponentials = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
    region = probabilities.argmax(axis=1).reshape(shape)
    xx = grid["raw"][:, 0].reshape(shape)
    yy = grid["raw"][:, 1].reshape(shape)
    ax.clear()  # Prevent contours and legends from accumulating between frames.
    return plot_regions(ax, xx, yy, region, X, y)


def save_learning_replay(weights, biases, history, grid, shape, X, y, output_dir):
    """Save the Task 4 animation, three snapshots and all recorded accuracies."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = np.asarray(history["epoch"], dtype=int)
    if (len(weights) != len(biases) or len(weights) != len(history)
            or not np.array_equal(epochs, np.arange(len(weights)))):
        raise ValueError("Saved states and history must have matching consecutive epochs.")

    def draw_epoch(ax, epoch):
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, shape, X, y)
        ax.set_title(f"Saved state: epoch {epoch}\n"
                     f"Train {history['train_accuracy'][epoch]:.1%} | "
                     f"Validation {history['val_accuracy'][epoch]:.1%}")

    # Show every fifth saved state (61 frames for epochs 0..300), including last.
    frames = np.unique(np.r_[epochs[::5], epochs[-1]])
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    fig.suptitle("Saved softmax classifier learning replay")
    animation = FuncAnimation(fig, lambda epoch: draw_epoch(ax, int(epoch)),
                              frames=frames, interval=125, blit=False,
                              repeat=True)
    try:
        animation.save(output_dir / "learning_replay.gif",
                       writer=PillowWriter(fps=8), dpi=100)
    finally:
        plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4), layout="constrained")
    for ax, epoch in zip(axes, (0, len(weights) // 2, len(weights) - 1)):
        draw_epoch(ax, epoch)
    fig.suptitle("Saved learning states | Background: prediction | Points: observed species")
    try:
        fig.savefig(output_dir / "learning_snapshots.png", dpi=160)
    finally:
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(epochs, history["train_accuracy"], label="Training (105 flowers)")
    ax.plot(epochs, history["val_accuracy"], linestyle="--",
            label="Validation (45 flowers)")
    ax.set(xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1.02),
           xlim=(epochs[0], epochs[-1]), title="Saved softmax classifier accuracy history")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.2)
    try:
        fig.savefig(output_dir / "learning_history.png", dpi=160)
    finally:
        plt.close(fig)
