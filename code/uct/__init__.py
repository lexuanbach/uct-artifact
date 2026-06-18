"""UCT: Uncertainty-Aware Community Tracking in temporal networks.

A supra-Laplacian spectral tracker that attaches a principled per-node
membership-uncertainty (Davis--Kahan eigenspace radius and a parametric
bootstrap over the adjacency) and detects community-structure change-points.
"""
from . import data, embed, uncertainty, tracker, changepoint, baselines, metrics

__all__ = ["data", "embed", "uncertainty", "tracker", "changepoint", "baselines", "metrics"]
