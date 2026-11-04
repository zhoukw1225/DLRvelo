"""Nonlinear-static Simulation model package.

This package keeps the precomputed, time-invariant LR scores from
``models_static`` and replaces the fixed first-order LR-to-TF response with a
generalized Hill response, ``V * x**p / (K**p + x**p)``.  All TF-LR edges
share one learned exponent in the range 0.5--2.0, initialized at p=1 so the
model starts from the original static response.
"""
