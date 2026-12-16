# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/align_object/math_matrix.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
import numpy as np
from mathutils import Euler, Matrix, Vector


def np_matrix_dot(np_co, matrix):
    np_co = np.insert(np_co, 3, 1, axis=1).T
    np_co[:] = np.dot(matrix, np_co)
    np_co /= np_co[3, :]
    np_co = np_co.T
    np_co = np_co[:, :3]
    return np_co


def location_to_matrix(location: Vector) -> Matrix:
    return Matrix.Translation(location)


def rotation_to_matrix(rotation: Euler) -> Matrix:
    return rotation.to_matrix().to_4x4()


def scale_to_matrix(scale: Vector) -> Matrix:
    matrix = Matrix()
    for i in range(3):
        matrix[i][i] = scale[i]
    return matrix
