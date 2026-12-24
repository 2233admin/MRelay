"""Run with Blender --factory-startup -b --python-exit-code 1 --python tests/test_view_fit.py."""
import json
import sys
from pathlib import Path


def main():
    import bpy
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools'))
    from MRelay.automation.view_fit import compare_views
    ctx = bpy.context
    assert bpy.app.background
    cube = ctx.object
    assert cube.name == 'Cube'
    initial = len(bpy.data.meshes)
    def rect(x, y, origin='observed'):
        return dict(origin=origin, outline=[[x, -1], [y, -1], [y, 1], [x, 1]])
    fit = compare_views(ctx, [cube], {'front':rect(-1, 1)})
    assert fit['min_iou'] == 1 and fit['views']['front']['worst_row'] is None
    cube.location = (2, 5, 0)
    ctx.view_layer.update()
    specs = dict(front=rect(1, 3), left=rect(-6, -4), right=rect(4, 6), back=rect(-3, -1, 'inferred'))
    fit = compare_views(ctx, [cube.name], specs)
    assert fit['min_iou'] == 1 and fit['views']['back']['origin'] == 'inferred'
    specs['front'] = rect(2, 4)
    fit = compare_views(ctx, [cube], specs)
    row = fit['views']['front']
    assert abs(fit['min_iou']-1/3)<1e-8 and row['overfill']==row['underfill']==.5
    assert row['worst_row']['actual']==[[1.,3.]] and row['worst_row']['expected']==[[2.,4.]]
    assert row['worst_row']['parts']==['Cube'] and row['worst_row']['mismatch_width']==2
    json.dumps(fit,allow_nan=False)
    assert len(bpy.data.meshes)==initial
    # Check duplicate coverage and an internal gap. Bounding boxes would falsely score 1.
    other=cube.copy()
    ctx.collection.objects.link(other)
    ctx.view_layer.update()
    assert compare_views(ctx,[other,cube],{'front':rect(1,3)})['min_iou']==1
    other.location.x=6
    ctx.view_layer.update()
    fit=compare_views(ctx,[other,cube],{'front':rect(1,7)})
    assert abs(fit['min_iou']-2/3)<1e-8
    assert fit['views']['front']['worst_row']['actual']==[[1.,3.],[5.,7.]]
    # A live modifier contributes to the evaluated view.
    arr=cube.modifiers.new('Array','ARRAY')
    arr.count=2
    ctx.view_layer.update()
    selection=set(ctx.selected_objects)
    assert compare_views(ctx,[other,cube],{'front':rect(1,7)})['min_iou']==1
    assert cube.modifiers[0]==arr and ctx.object==cube and set(ctx.selected_objects)==selection
    for bad in ({'unknown':rect(1,3)}, {'front':rect(1,3,'unknown')},
                {'front':dict(origin='observed',outline=[[0,0],[2,2],[2,0],[0,2]])}):
        try:
            compare_views(ctx,[cube],bad)
        except ValueError:
            continue
        raise AssertionError('invalid input accepted')
    print('VIEW FIT PASS')


if __name__=='__main__':
    main()
