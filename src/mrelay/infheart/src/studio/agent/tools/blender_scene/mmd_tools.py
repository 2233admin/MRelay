# SPDX-License-Identifier: GPL-3.0-only
"""Skill-gated, main-thread MMD tools in the Studio's native approval pipeline."""
from .spec import (ToolSpec,ToolOutcome,INSPECT_ACTION,SCENE_EDIT_ACTION,
                   object_schema,string_param,boolean_param,integer_param)


def _call(values,ctx,action):
    try:
        from .......mmd import assistant
        report=assistant.dispatch(action=action,**values)
        return ToolOutcome(data=report,text=assistant.brief(report),is_error=not report.get('completed',True))
    except Exception as exc:
        return ToolOutcome.error(str(exc))


SPECS=(
    ToolSpec(name='check_mmd_clip',description='Sample actual animation for stretching, gaps and hair/arm and skirt/leg intersections on a named MRelay character. Restores playhead.',
        parameters=object_schema({'name':string_param('Inspected character name.')},required=['name']),
        action=INSPECT_ACTION,handler=lambda p,c:_call(p,c,'clip_check'),timeout_seconds=120,
        approval_title='抽检当前角色动画',skill='mmd-character'),
    ToolSpec(name='bake_mmd_kawaii',description='Only on explicit request after inspection. Bake hair or skirt bone dynamics with body capsules on a separate NLA track over 4–720 animated preview or scene frames. Preserves the action. May generate weighted chains on an auto-rig and mute legacy secondary keys. Check skipped parts and remaining contacts.',
        parameters=object_schema({'name':string_param('Exact inspected character root name.'),
            'part':string_param('Which chains to simulate.',enum=['BOTH','HAIR','SKIRT'],default='BOTH'),
            'level':string_param('Swing strength.',enum=['GENTLE','NORMAL','STRONG'],default='NORMAL'),
            'support':string_param('Auto-rig skirt support. HOOP for supported skirts, BASIC for simple sway.',
                                   enum=['AUTO','HOOP','BASIC'],default='AUTO')},required=['name']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'kawaii'),timeout_seconds=180,
        approval_title='烘焙 Kawaii 发束与裙摆骨链',skill='mmd-character'),
    ToolSpec(name='bake_mmd_secondary',description='Only on explicit request for legacy shape-key inertia on one auto-bound mesh. No collision solver. Never combine with Kawaii.',
        parameters=object_schema({'name':string_param('Inspected character name.')},required=['name']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'secondary'),timeout_seconds=180,
        approval_title='烘焙形态键近似回摆',skill='mmd-character'),
    ToolSpec(name='prepare_mmd_character',description='Prepare one inspected character for animation on explicit request. Bind a copy of one unrigged upright mesh with finger and hard-part detection, or keep its existing rig and correct safe weight defects. Recheck poses and report remaining risks. No changes to actions, expressions or physics.',
        parameters=object_schema({'name':string_param('Exact name returned by inspection.')},required=['name']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'prepare'),timeout_seconds=180,
        approval_title='整理角色、复核绑定和组合动作',skill='mmd-character'),
    ToolSpec(name='inspect_mmd_character',description='Local character and mesh diagnosis, including existing rigs and static models. Empty name uses active character. Returns root name, rig, face, hair/skirt, physics blockers and weights. No network.',
        parameters=object_schema({'name':string_param('Character root or child object.',default=''),
            'detailed':boolean_param('Include local region and visibility checks.',default=False)}),
        action=INSPECT_ACTION,handler=lambda p,c:_call(p,c,'inspect'),
        approval_title='检查 MMD 角色',skill='mmd-character'),
    ToolSpec(name='bind_mmd_character',description='Create a local skinned Rigify copy of one existing unrigged upright mesh by exact name. Original kept hidden. Inspect first.',
        parameters=object_schema({'name':string_param('Existing unrigged mesh object name.')},required=['name']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'bind'),timeout_seconds=120,
        approval_title='在副本上创建人形绑定',skill='mmd-character'),
    ToolSpec(name='create_mmd_mouth',description='Only on explicit request after detailed inspection confirms mouth candidates. Add three mouth shape keys to an unkeyed MRelay auto-rig. Does not create a blink.',
        parameters=object_schema({'name':string_param('Exact inspected MRelay character name.')},required=['name']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'mouth'),timeout_seconds=120,
        approval_title='在绑定副本上创建嘴部形态键',skill='mmd-character'),
    ToolSpec(name='repair_mmd_expression',description='On explicit request, fix isolated non-face points in facial keys identified by detailed inspection. Preserve original shape keys.',
        parameters=object_schema({'name':string_param('Inspected character name.'),
            'restore':boolean_param('Restore earlier expression coordinates.',default=False)},required=['name']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'expression'),timeout_seconds=120,
        approval_title='修复或恢复表情误动点',skill='mmd-character'),
    ToolSpec(name='animate_mmd_character',description='Animate a named MRelay role with native editable curves. One optional new camera. Never replaces an existing action. Check completed and issues. No external service or final render.',
        parameters=object_schema({'name':string_param('Exact inspected MRelay character name.'),
            'beats':string_param('1-12 comma separated LOOK_LEFT,LOOK_RIGHT,CENTER,NOD,SHAKE,TILT_LEFT,TILT_RIGHT,BOW,BLINK,WAIT. Repeat tokens for repeated gestures.'),
            'camera':string_param('Keep camera or create one new shot.',enum=['KEEP','FULL','MID','PUSH','PULL','MID_PUSH'],default='KEEP'),
            'seconds':integer_param('Total duration, at least 0.6 s per gesture.',minimum=2,maximum=30,default=5),
            'repair':boolean_param('Check first and correct minor weight and seam errors.',default=True)},required=['name','beats']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'animate'),timeout_seconds=180,
        approval_title='本地生成角色动作与镜头',skill='mmd-character'),
    ToolSpec(name='finish_mmd_character',description='Local checks and conservative correction of weights and seams. Recheck pose strain. Keep original rig and physics unless explicitly requested.',
        parameters=object_schema({'name':string_param('Exact inspected character name.'),
            'dynamics':boolean_param('Rebuild supported skirt and hair physics, resetting unbaked simulation.',default=False),
            'mode':string_param('Control rig',enum=['KEEP','MMD','HYBRID','BLENDER'],default='KEEP')},required=['name']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'finish'),timeout_seconds=150,
        approval_title='检查、修复并复核角色',skill='mmd-character'),
    ToolSpec(name='adjust_mmd_character',description='Apply requested changes to named inspected MMD role. Keeps other settings. Changing physics resets unbaked cache. Returns verified local summary.',
        parameters=object_schema({'name':string_param('Exact root object from inspection.'),
            'mode':string_param('Rigify BLENDER, HYBRID or original MMD.',enum=['KEEP','MMD','HYBRID','BLENDER'],default='KEEP'),
            'hair':string_param('Hair physics.',enum=['KEEP','SPRING','MMD','DAMPED','OFF'],default='KEEP'),
            'skirt':string_param('PROXY for separated panels, CLOTH for connected fabric.',enum=['KEEP','PROXY','CLOTH','MMD','OFF'],default='KEEP'),
            'seams':boolean_param('Align small weight differences on verified seam pairs. No topology edits.',default=False),
            'repair':boolean_param('Conservatively repair supported weights.',default=False)},required=['name']),
        action=SCENE_EDIT_ACTION,handler=lambda p,c:_call(p,c,'apply'),timeout_seconds=120,
        approval_title='调整 MMD 绑定、权重与物理',skill='mmd-character'),
)

