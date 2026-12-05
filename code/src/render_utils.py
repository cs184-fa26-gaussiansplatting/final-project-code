def composite_background(colors, alphas, background):
    if background is None:
        return colors
    return colors + (1.0 - alphas) * background
