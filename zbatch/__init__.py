"""zbatch — batch image-to-image transformations via RunPod Z-Image Turbo.

Local pipeline:
    input images -> authenticated localhost image server -> ngrok HTTPS tunnel
    -> RunPod z-image-turbo /runsync -> downloaded results -> output/ + manifest
"""

__version__ = "1.0.0"
