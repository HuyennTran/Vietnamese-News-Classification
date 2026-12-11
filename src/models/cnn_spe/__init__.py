"""CNN-SPE adaptation for Vietnamese news classification.

Reference: Oh & Kim (2020), AACL-IJCNLP, doi:10.18653/v1/2020.aacl-main.8.
Educational reimplementation, not the authors' official source code.
"""

from .model import CNNSPE, sinusoidal_positions

__all__ = ["CNNSPE", "sinusoidal_positions"]
