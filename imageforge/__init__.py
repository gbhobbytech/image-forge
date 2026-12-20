"""ImageForge: autonomous local image generation, evaluation and refinement.

Controller: a llama.cpp vision model interprets briefs, writes prompts and
evaluates images.
Worker: ComfyUI generates the images through its HTTP API.
Both can run on the same computer or on different ones.
"""

__version__ = "0.5.0"
