"""Blender UI: N-panel 'MoCap Refine' with clean, export and agent controls.

Everything heavy lives in core/ and blender/pipeline.py. The operators here only read
settings, call those functions and report results.
"""

import json
import os

import bpy
from bpy.props import EnumProperty, FloatProperty, StringProperty
from bpy.types import Operator, Panel

from .. import agent
from ..core import params as P
from . import pipeline

_last = {'summary': None}


def _armature(context):
    obj = context.view_layer.objects.active
    if obj is None or obj.type != 'ARMATURE' or obj.animation_data is None or obj.animation_data.action is None:
        return None
    return obj


def _on_mix_update(scene, context):
    """Live blend: re-write the corrected action between the original and the cleaned values."""
    pairs = _last.get('pairs')
    arm = _armature(context)
    if not pairs or arm is None or arm.animation_data.action.name != _last.get('clean_name'):
        return
    pipeline.apply_mix(pairs, scene.mocap_refine_mix)


def _table(context):
    text = context.scene.mocap_refine_table.strip()
    return P.validate_table(json.loads(text)) if text else {}


class MOCAP_OT_clean(Operator):
    bl_idname = 'mocap_refine.clean'
    bl_label = 'Clean motion'
    bl_description = 'Clean the active armature action per bone. The raw action is kept.'

    def execute(self, context):
        arm = _armature(context)
        if arm is None:
            self.report({'ERROR'}, 'Select an armature that has an action.')
            return {'CANCELLED'}
        try:
            table = _table(context)
        except (ValueError, json.JSONDecodeError) as exc:
            self.report({'ERROR'}, f'Settings rejected: {exc}')
            return {'CANCELLED'}
        fps = pipeline.fps_of(context.scene)
        clean, summary, pairs = pipeline.clean_action(arm, table, fps)
        _last['summary'] = summary
        _last['pairs'] = pairs
        _last['clean_name'] = clean.name
        context.scene.mocap_refine_mix = 1.0
        context.scene.mocap_refine_report = json.dumps(summary['report_after'], separators=(',', ':'))
        if not summary['raw_unchanged']:
            self.report({'ERROR'}, 'Raw action changed unexpectedly. Check the result.')
            return {'CANCELLED'}
        self.report({'INFO'}, f'Cleaned to {clean.name}; max lag {summary["lag_max_frames"]} frames.')
        return {'FINISHED'}


class MOCAP_OT_find_loop(Operator):
    bl_idname = 'mocap_refine.find_loop'
    bl_label = 'Find loop'
    bl_description = 'Set the scene range to the best seamless loop in the corrected clip'

    def execute(self, context):
        pairs = _last.get('pairs')
        if not pairs:
            self.report({'ERROR'}, 'Clean the motion first.')
            return {'CANCELLED'}
        arm = _armature(context)
        act = arm.animation_data.action if arm else None
        if act is None or act.name != _last.get('clean_name'):
            self.report({'ERROR'}, 'Make the corrected action active first.')
            return {'CANCELLED'}
        from ..core import looptrim
        import numpy as np
        stacked = np.concatenate([pr['clean'] for pr in pairs], axis=1)
        first = int(act.frame_range[0])
        # 60 frames (2 s at 30 fps) minimum: very short loops match easily but rarely look natural.
        s, e, cost = looptrim.best_loop(stacked, min_len=60, window=5)
        context.scene.frame_start = first + s
        context.scene.frame_end = first + e - 1  # frame e matches frame s, so drop it
        self.report({'INFO'}, f'Loop frames {first + s}-{first + e - 1} (match cost {cost:.5f}).')
        return {'FINISHED'}


class MOCAP_OT_export_fbx(Operator):
    bl_idname = 'mocap_refine.export_fbx'
    bl_label = 'Export FBX (Unity)'
    bl_description = 'Export the active armature with its current action for Unity (Y up, -Z forward).'

    filepath: StringProperty(subtype='FILE_PATH')

    def invoke(self, context, event):
        if _armature(context) is None:
            self.report({'ERROR'}, 'Select an armature that has an action.')
            return {'CANCELLED'}
        self.filepath = os.path.join(os.path.expanduser('~'), 'Desktop', 'mocap_refine_clip.fbx')
        return context.window_manager.invoke_props_dialog(self)

    def execute(self, context):
        arm = _armature(context)
        if arm is None:
            return {'CANCELLED'}
        scene = context.scene
        # The FBX exporter bakes the scene's frame range, not the action's. Match the scene
        # to the action's real key range for the export, then put the scene back.
        act = arm.animation_data.action
        first, last = act.frame_range
        saved = (scene.frame_start, scene.frame_end)
        # The FBX exporter/importer pair shifts the clip one frame later and includes the
        # end frame, so export one frame earlier on both ends to round-trip exactly.
        scene.frame_start, scene.frame_end = int(first) - 1, int(round(last)) - 1
        try:
            bpy.ops.object.select_all(action='DESELECT')
            arm.select_set(True)
            context.view_layer.objects.active = arm
            bpy.ops.export_scene.fbx(
                filepath=self.filepath, use_selection=True, object_types={'ARMATURE'},
                bake_anim=True, bake_anim_use_all_bones=True, bake_anim_use_nla_strips=False,
                bake_anim_use_all_actions=False, add_leaf_bones=False,
                axis_forward='-Z', axis_up='Y', apply_unit_scale=True,
                apply_scale_options='FBX_SCALE_ALL',
            )
        finally:
            scene.frame_start, scene.frame_end = saved
        self.report({'INFO'}, f'Exported {os.path.basename(self.filepath)} '
                              f'({int(first)}-{int(round(last))})')
        return {'FINISHED'}


class MOCAP_OT_ask_agent(Operator):
    bl_idname = 'mocap_refine.ask_agent'
    bl_label = 'Send to agent'
    bl_description = 'Send the prompt and report to the Claude Code session; proposal goes to Pending.'

    def execute(self, context):
        summary = _last['summary']
        if summary is None:
            self.report({'ERROR'}, 'Clean the motion first so there is a report to send.')
            return {'CANCELLED'}
        project = context.scene.mocap_refine_project or os.path.expanduser('~')
        try:
            proposal = agent.ask(project, summary['report_after'], _table(context),
                                 context.scene.mocap_refine_prompt,
                                 quality=context.scene.mocap_refine_quality)
        except Exception as exc:  # the agent is optional; report, never crash Blender
            self.report({'ERROR'}, f'Agent unavailable: {exc}')
            return {'CANCELLED'}
        context.scene.mocap_refine_pending = json.dumps(proposal, indent=2)
        self.report({'INFO'}, 'Proposal ready. Review it, then Apply.')
        return {'FINISHED'}


class MOCAP_OT_apply_pending(Operator):
    bl_idname = 'mocap_refine.apply_pending'
    bl_label = 'Apply proposal'

    def execute(self, context):
        if not context.scene.mocap_refine_pending:
            return {'CANCELLED'}
        context.scene.mocap_refine_table = context.scene.mocap_refine_pending
        context.scene.mocap_refine_pending = ''
        self.report({'INFO'}, 'Proposal copied into the settings table. Run Clean to apply.')
        return {'FINISHED'}


class MOCAP_PT_panel(Panel):
    bl_label = 'MoCap Refine'
    bl_idname = 'MOCAP_PT_panel'
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'MoCap Refine'

    def draw(self, context):
        layout = self.layout
        scene = context.scene
        layout.prop(scene, 'mocap_refine_project')
        layout.operator(MOCAP_OT_clean.bl_idname, icon='MOD_SMOOTH')
        layout.prop(scene, 'mocap_refine_mix', slider=True)
        layout.label(text='0 = original capture, 1 = corrected')
        layout.operator(MOCAP_OT_find_loop.bl_idname, icon='FILE_REFRESH')
        layout.operator(MOCAP_OT_export_fbx.bl_idname, icon='EXPORT')

        box = layout.box()
        box.label(text='Per-bone settings (JSON)')
        box.prop(scene, 'mocap_refine_table', text='')

        box = layout.box()
        box.label(text='Agent')
        box.prop(scene, 'mocap_refine_quality', text='Quality')
        box.prop(scene, 'mocap_refine_prompt', text='')
        box.operator(MOCAP_OT_ask_agent.bl_idname, icon='QUESTION')
        if scene.mocap_refine_pending:
            box.label(text='Pending proposal:')
            box.prop(scene, 'mocap_refine_pending', text='')
            box.operator(MOCAP_OT_apply_pending.bl_idname, icon='CHECKMARK')

        if scene.mocap_refine_report:
            layout.label(text='Last report (compact):')
            layout.prop(scene, 'mocap_refine_report', text='')


CLASSES = (MOCAP_OT_clean, MOCAP_OT_find_loop, MOCAP_OT_export_fbx, MOCAP_OT_ask_agent,
           MOCAP_OT_apply_pending, MOCAP_PT_panel)


def register_props():
    bpy.types.Scene.mocap_refine_project = StringProperty(
        name='Project folder', subtype='DIR_PATH', default='')
    bpy.types.Scene.mocap_refine_table = StringProperty(
        name='Settings', default='', description='Per-bone settings as JSON (see params.py)')
    bpy.types.Scene.mocap_refine_prompt = StringProperty(
        name='Prompt', default='', description='What to change, in plain words')
    bpy.types.Scene.mocap_refine_quality = EnumProperty(
        name='Quality',
        items=[('save', 'Save tokens', 'Smallest request'),
               ('balanced', 'Balanced', 'Medium detail'),
               ('best', 'Best quality', 'Full detail (default)')],
        default=agent.DEFAULT_QUALITY)
    bpy.types.Scene.mocap_refine_pending = StringProperty(default='')
    bpy.types.Scene.mocap_refine_report = StringProperty(default='')
    bpy.types.Scene.mocap_refine_mix = FloatProperty(
        name='Original / corrected', min=0.0, max=1.0, default=1.0,
        description='0 = original capture, 1 = fully corrected. Blends live.',
        update=_on_mix_update)


def unregister_props():
    for name in ('mocap_refine_project', 'mocap_refine_table', 'mocap_refine_prompt',
                 'mocap_refine_quality', 'mocap_refine_pending', 'mocap_refine_report',
                 'mocap_refine_mix'):
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)


def register():
    register_props()
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
    unregister_props()
