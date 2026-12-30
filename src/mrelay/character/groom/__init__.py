# SPDX-License-Identifier: GPL-3.0-only
"""Cartoon hair made of mesh locks: a stack of operators, then one solve for the whole head.

A mesh is a tuple (V, F, nF, creases, tips, meta). V are its points, F its faces, creases {(a, b): sharpness}, tips the
points of the rings scaled to nothing, meta says which faces and which three lines (edge, ridge, edge) make up each lock.
Points and faces never change here, points only move: a stack can always be switched off or run again.
"""

TIP = 0.006  # points nearer than this are one ring scaled to nothing, in head units
