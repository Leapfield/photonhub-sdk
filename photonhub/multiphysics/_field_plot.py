"""Plotting of a field.

``Field.plot`` calls :func:`plot_field` by this name. It draws on ``ax`` (a
new figure without one), returns the axes it drew on and never calls
``show``. A field on one axis is a line; a field on two axes is drawn cell by
cell with a colour bar. Matplotlib is imported at the first plot.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .fields import Field

__all__ = ["plot_field"]


def plot_field(field: Field, ax=None, **kwargs):
    """Draw ``field`` on ``ax`` and return the axes.

    Keywords go to the drawing call: ``Axes.plot`` for a field on one axis,
    ``Axes.pcolormesh`` for a field on two. A complex field is drawn by its
    magnitude. A field with components, or on three axes, does not fit one
    picture and is refused with the way to reduce it."""
    grid = field.grid
    if field.components:
        raise ValueError(
            f"the field {field.quantity!r} has the components {list(field.components)}, and one "
            "picture holds one of them: plot field.component(name)")
    if len(grid.axes) > 2:
        raise ValueError(
            f"the field {field.quantity!r} is sampled on the {len(grid.axes)} axes {list(grid.axes)}, "
            "and a picture holds a line or a plane: take a plane first with "
            "field.with_grid(grid), a grid of two axes that fixes the third")
    if len(grid.axes) == 2 and grid.edges_um is None and min(grid.shape) < 2:
        raise ValueError(
            f"the field {field.quantity!r} has one sample along an axis and no cell edges, so its "
            "samples have no extent to draw: give the grid its edges_um")

    import matplotlib.pyplot as plt

    values = field.values
    label = f"{field.quantity} ({field.unit})"
    if np.iscomplexobj(values):
        values = np.abs(values)
        label = f"|{field.quantity}| ({field.unit})"
    if ax is None:
        _, ax = plt.subplots()

    if len(grid.axes) == 1:
        ax.plot(grid.coords_um[0], values, **kwargs)
        ax.set_xlabel(f"{grid.axes[0]} (µm)")
        ax.set_ylabel(label)
        return ax

    # values are indexed [first axis, second axis]; the mesh wants rows along
    # the vertical axis
    if grid.edges_um is not None:
        mesh = ax.pcolormesh(grid.edges_um[0], grid.edges_um[1], values.T, **kwargs)
    else:
        kwargs.setdefault("shading", "nearest")
        mesh = ax.pcolormesh(grid.coords_um[0], grid.coords_um[1], values.T, **kwargs)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{grid.axes[0]} (µm)")
    ax.set_ylabel(f"{grid.axes[1]} (µm)")
    ax.figure.colorbar(mesh, ax=ax, label=label)
    return ax
