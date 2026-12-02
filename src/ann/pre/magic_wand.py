
from PIL import Image
import numpy as np
import cv2


def magic_wand(image: Image.Image, tolerance: int = 20, connectivity: int = 8, fill_color=(0, 0, 0), mask_as_channel: bool = False, decay: float = 1.0):
    """
    Magic-wand segmentation using luminance instead of RGB.

    Args:
        image: Input PIL image.
        tolerance: Maximum luminance difference (0-255).
        connectivity: 4 or 8 pixel connectivity.
        fill_color: RGB color used outside the selected region.
        mask_as_channel: If True, append the mask as an alpha channel.
        decay: Fade intensity (0-1).
               0 = original image.
               1 = original hard-cutoff behavior.
               0.02 suggested

    Returns:
        PIL RGB image, or PIL RGBA image if mask_as_channel=True.
    """

    decay = np.clip(decay, 0.0, 1.0)

    image = image.convert("RGB")
    img = np.array(image)

    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2

    # Convert RGB to luminance
    luminance = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    # Prepare flood-fill mask
    flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)

    # Flood fill based only on luminance
    cv2.floodFill(
        luminance.copy(),
        flood_mask,
        seedPoint=(cx, cy),
        newVal=0,
        loDiff=tolerance,
        upDiff=tolerance,
        flags=(
            connectivity
            | cv2.FLOODFILL_FIXED_RANGE
            | cv2.FLOODFILL_MASK_ONLY
            | (255 << 8)
        ),
    )

    mask = flood_mask[1:-1, 1:-1]

    # Decay = 0: preserve the original image
    if decay == 0:
        if mask_as_channel:
            alpha = np.full((h, w), 255, dtype=np.uint8)
            result = np.dstack((img, alpha))
            return Image.fromarray(result, mode="RGBA")

        return Image.fromarray(img, mode="RGB")

    
    # Calculate distance from the selected region
    binary_mask = (mask > 0).astype(np.uint8)

    distance = cv2.distanceTransform(
        1 - binary_mask,
        cv2.DIST_L2,
        3
    )

    # Calculate fade strength
    fade = np.clip(1.0 - decay * distance, 0.0, 1.0)

    if mask_as_channel:
        # Preserve original RGB; apply decay only to alpha
        alpha = (fade * 255).astype(np.uint8)
        result = np.dstack((img, alpha))
        return Image.fromarray(result, mode="RGBA")

    # Blend original image with fill color
    fade = fade[..., np.newaxis]
    fill = np.array(fill_color, dtype=np.float32)

    result = (
        img.astype(np.float32) * fade
        + fill * (1.0 - fade)
    )

    result = np.clip(result, 0, 255).astype(np.uint8)

    return Image.fromarray(result, mode="RGB")

