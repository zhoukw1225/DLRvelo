from .Input_prepare import *


def PrerocessSimuData(*args, **kwargs):
    return PrerocessData(*args, **kwargs)


def calculate_groundTruth_velo_v0(adata):
    return calculate_groundTruth_velo(adata, 0)
