# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/align_object/align_props_constants.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
"""RNA 常量（自 MP7Tools/utils/items.py 裁剪）。"""

ENUM_AXIS = [
    ("X", "X", "X Axis"),
    ("Y", "Y", "Y Axis"),
    ("Z", "Z", "Z Axis"),
]

AXIS_ENUM_PROPERTY = dict(
    name="对齐轴",
    description="Select the axis to be aligned, multiple choices are allowed",
    items=ENUM_AXIS,
    options={"ENUM_FLAG", "SKIP_SAVE"},
)

ALIGN_METHOD_PROPERTY = dict(
    items=[
        ("MIN", "最小", "Align to Min Point"),
        ("CENTER", "中心", "Center Align"),
        ("MAX", "最大", "Align to Max Point"),
    ],
    default="CENTER",
)

DEFAULT_XYZ_ENUM = 263  # X|Y|Z for ENUM_FLAG bitmask

ENUM_DISTRIBUTION_SORTED_AXIS = [
    ("0", "X", "Sort distribution by X axis"),
    ("1", "Y", "Sort distribution by Y axis"),
    ("2", "Z", "Sort distribution by Z axis"),
]

ENUM_DISTRIBUTION_MODE = [
    ("FIXED", "等间距", "Space objects evenly within overall bounds"),
    ("ADJUSTMENT", "自定间距", "Fixed spacing from active object"),
]

VALID_OBJ_TYPE = (
    "FONT",
    "OBJECT",
    "META",
    "SURFACE",
    "CURVES",
    "LATTICE",
    "POINTCLOUD",
    "GPENCIL",
    "GREASEPENCIL",
    "ARMATURE",
    "MESH",
)
