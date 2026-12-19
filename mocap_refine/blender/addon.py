"""Blender UI: N-panel 'MoCap Refine'. Settings are ordinary controls, not JSON.

Everything heavy lives in core/ and blender/pipeline.py. Operators here read the
controls, call those functions, and report results.
"""

import os

import bpy
import numpy as np
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       IntProperty, PointerProperty, StringProperty)
from bpy.types import Operator, Panel, PropertyGroup, UIList

from .. import agent
from ..core import looptrim
from ..core import params as P
from . import pipeline

GROUP_NAMES = ['root', 'spine', 'arms', 'fingers', 'legs', 'other']
GROUP_LABELS = {'root': 'Root (hips)', 'spine': 'Spine and head', 'arms': 'Arms and hands',
                'fingers': 'Fingers', 'legs': 'Legs and feet', 'other': 'Other bones'}

_last = {'summary': None, 'pairs': None, 'clean_name': None, 'pending': None}


# ---------------------------------------------------------------- property groups

def _param_props(default_overrides=None):
    """Five float controls with ranges and tooltips, from core/params.py."""
    d = dict(P.DEFAULTS, **(default_overrides or {}))
    tips = {
        'min_cutoff': 'Smoothing strength at slow speed. Lower = smoother.',
        'beta': 'How much fast motion is let through. Higher = less lag on fast moves.',
        'despike': 'Outlier threshold. Higher = fewer spikes removed.',
        'weight': '0 = leave the capture as it is, 1 = full cleanup.',
        'exaggerate': '1 = unchanged, above 1 pushes the motion away from its smoothed path.',
    }
    names = {'min_cutoff': 'Smoothing', 'beta': 'Fast-motion response', 'despike': 'Spike threshold',
             'weight': 'Cleanup amount', 'exaggerate': 'Exaggerate'}
    out = {}
    for key, (lo, hi) in P.RANGES.items():
        out[key] = FloatProperty(name=names[key], description=tips[key],
                                 min=lo, max=hi, default=float(d[key]))
    return out


class MOCAP_PG_params(PropertyGroup):
    __annotations__ = _param_props()


class MOCAP_PG_group(PropertyGroup):
    __annotations__ = {
        'enabled': BoolProperty(name='Custom', default=False,
                                description='Use these settings for this group instead of the defaults'),
        **_param_props(),
    }


class MOCAP_PG_groups(PropertyGroup):
    root: PointerProperty(type=MOCAP_PG_group)
    spine: PointerProperty(type=MOCAP_PG_group)
    arms: PointerProperty(type=MOCAP_PG_group)
    fingers: PointerProperty(type=MOCAP_PG_group)
    legs: PointerProperty(type=MOCAP_PG_group)
    other: PointerProperty(type=MOCAP_PG_group)


class MOCAP_PG_override(PropertyGroup):
    __annotations__ = {
        'bone': StringProperty(name='Bone', description='Pick a bone from the armature'),
        **_param_props(),
    }


def _on_mix_update(scene, context):
    """Live blend: re-write the corrected action between the original and the cleaned values."""
    pairs = _last.get('pairs')
    arm = _armature(context)
    if not pairs or arm is None or arm.animation_data.action.name != _last.get('clean_name'):
        return
    pipeline.apply_mix(pairs, scene.mocap_refine_mix)


# ---------------------------------------------------------------- table <-> controls

def _armature(context):
    obj = context.view_layer.objects.active
    if obj is None or obj.type != 'ARMATURE' or obj.animation_data is None or obj.animation_data.action is None:
        return None
    return obj


def _params_of(item):
    return {k: float(getattr(item, k)) for k in P.DEFAULTS}


def table_from_ui(scene):
    """Build the validated table the core understands, from the controls."""
    table = {'defaults': _params_of(scene.mocap_defaults), 'groups': {}, 'bones': {}}
    for name in GROUP_NAMES:
        g = getattr(scene.mocap_groups, name)
        if g.enabled:
            table['groups'][name] = _params_of(g)
    for o in scene.mocap_overrides:
        if o.bone:
            table['bones'][o.bone] = _params_of(o)
    return P.validate_table(table)


def apply_table_to_ui(scene, table):
    """Write a table (e.g. an accepted agent proposal) into the controls."""
    for k, v in table.get('defaults', {}).items():
        setattr(scene.mocap_defaults, k, float(v))
    for name in GROUP_NAMES:
        g = getattr(scene.mocap_groups, name)
        vals = table.get('groups', {}).get(name)
        g.enabled = vals is not None
        if vals:
            for k, v in vals.items():
                setattr(g, k, float(v))
    scene.mocap_overrides.clear()
    for bone, vals in table.get('bones', {}).items():
        item = scene.mocap_overrides.add()
        item.bone = bone
        for k, v in vals.items():
            setattr(item, k, float(v))


def describe_table(table):
    """Plain-language lines for the panel. Never shows JSON."""
    lines = []
    d = table.get('defaults', {})
    if d:
        lines.append('Defaults: ' + ', '.join(f'{k} {v:g}' for k, v in d.items()))
    for g, vals in table.get('groups', {}).items():
        lines.append(f'{GROUP_LABELS.get(g, g)}: ' + ', '.join(f'{k} {v:g}' for k, v in vals.items()))
    for b, vals in table.get('bones', {}).items():
        lines.append(f'Bone {b}: ' + ', '.join(f'{k} {v:g}' for k, v in vals.items()))
    return lines or ['No changes']


# ---------------------------------------------------------------- operators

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
            table = table_from_ui(context.scene)
        except ValueError as exc:
            self.report({'ERROR'}, f'Settings rejected: {exc}')
            return {'CANCELLED'}
        fps = pipeline.fps_of(context.scene)
        clean, summary, pairs = pipeline.clean_action(arm, table, fps)
        _last.update(summary=summary, pairs=pairs, clean_name=clean.name)
        context.scene.mocap_refine_mix = 1.0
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
        arm = _armature(context)
        act = arm.animation_data.action if arm else None
        if not pairs or act is None or act.name != _last.get('clean_name'):
            self.report({'ERROR'}, 'Clean the motion first, and make the corrected action active.')
            return {'CANCELLED'}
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
        # The FBX exporter bakes the scene range. Set it to the action's keys for the export,
        # one frame earlier at both ends so the import round-trips exactly, then restore it.
        first, last = arm.animation_data.action.frame_range
        saved = (scene.frame_start, scene.frame_end)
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
        self.report({'INFO'}, f'Exported {os.path.basename(self.filepath)}')
        return {'FINISHED'}


class MOCAP_OT_add_override(Operator):
    bl_idname = 'mocap_refine.add_override'
    bl_label = 'Add bone override'
    bl_description = 'Add a per-bone override, starting from the current defaults'

    def execute(self, context):
        scene = context.scene
        item = scene.mocap_overrides.add()
        arm = _armature(context)
        if arm is not None and arm.data.bones.active is not None:
            item.bone = arm.data.bones.active.name
        for k in P.DEFAULTS:
            setattr(item, k, getattr(scene.mocap_defaults, k))
        scene.mocap_overrides_index = len(scene.mocap_overrides) - 1
        return {'FINISHED'}


class MOCAP_OT_remove_override(Operator):
    bl_idname = 'mocap_refine.remove_override'
    bl_label = 'Remove bone override'

    def execute(self, context):
        scene = context.scene
        i = scene.mocap_overrides_index
        if 0 <= i < len(scene.mocap_overrides):
            scene.mocap_overrides.remove(i)
            scene.mocap_overrides_index = max(0, min(i, len(scene.mocap_overrides) - 1))
        return {'FINISHED'}


class MOCAP_OT_ask_agent(Operator):
    bl_idname = 'mocap_refine.ask_agent'
    bl_label = 'Send to agent'
    bl_description = ('Send the prompt and report to the Claude Code session. Blender waits for '
                      'the reply, so it may pause for a while.')

    def execute(self, context):
        summary = _last.get('summary')
        if summary is None:
            self.report({'ERROR'}, 'Clean the motion first so there is a report to send.')
            return {'CANCELLED'}
        scene = context.scene
        project = scene.mocap_refine_project or os.path.expanduser('~')
        frames = None
        try:
            frames = _video_frames(context, project)
        except (RuntimeError, OSError) as exc:
            self.report({'WARNING'}, f'Video frames skipped: {exc}')
        try:
            proposal = agent.ask(project, summary['report_after'], table_from_ui(scene),
                                 scene.mocap_refine_prompt, quality=scene.mocap_refine_quality,
                                 frames=frames)
        except Exception as exc:  # the agent is optional; report, never crash Blender
            self.report({'ERROR'}, f'Agent unavailable: {exc}')
            return {'CANCELLED'}
        _last['pending'] = proposal
        scene.mocap_refine_pending = '\n'.join(describe_table(proposal))
        self.report({'INFO'}, 'Proposal ready. Review it, then Apply.')
        return {'FINISHED'}


def _video_frames(context, project):
    """Opt-in: sample still frames of the video for the agent. Empty unless enabled.

    Frames are evenly spaced across the clip, count set by quality. Sending a real
    person's image to the model is a choice the user makes for each clip.
    """
    scene = context.scene
    if not scene.mocap_video_use:
        return None
    count = agent.FRAMES_BY_QUALITY.get(scene.mocap_refine_quality, 0)
    video = bpy.path.abspath(scene.mocap_video_path)
    arm = _armature(context)
    if count <= 0 or not video or not os.path.isfile(video) or arm is None:
        return None
    from ..core import goalpack
    act = arm.animation_data.action
    first, last = act.frame_range
    picks = np.linspace(first, last, count).round().astype(int).tolist()
    fps = pipeline.fps_of(scene)
    samples = goalpack.sample_frames([[f, f] for f in picks], int(first), fps,
                                     float(scene.mocap_video_start), per_segment=1)
    out_dir = os.path.join(project, '.mocap_refine', 'frames')
    paths = goalpack.extract(video, samples, out_dir, width=480)
    return [p for _, p in paths]


class MOCAP_OT_apply_pending(Operator):
    bl_idname = 'mocap_refine.apply_pending'
    bl_label = 'Apply proposal'
    bl_description = 'Copy the agent proposal into the controls. Run Clean motion to apply it.'

    def execute(self, context):
        if not _last.get('pending'):
            return {'CANCELLED'}
        apply_table_to_ui(context.scene, _last['pending'])
        _last['pending'] = None
        context.scene.mocap_refine_pending = ''
        self.report({'INFO'}, 'Proposal copied into the controls. Run Clean motion to apply it.')
        return {'FINISHED'}


class MOCAP_OT_discard_pending(Operator):
    bl_idname = 'mocap_refine.discard_pending'
    bl_label = 'Discard proposal'

    def execute(self, context):
        _last['pending'] = None
        context.scene.mocap_refine_pending = ''
        return {'FINISHED'}


# ---------------------------------------------------------------- UI

class MOCAP_UL_overrides(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        arm = context.view_layer.objects.active
        row = layout.row(align=True)
        if arm is not None and arm.type == 'ARMATURE':
            row.prop_search(item, 'bone', arm.data, 'bones', text='', icon='BONE_DATA')
        else:
            row.prop(item, 'bone', text='', icon='BONE_DATA')


def _draw_params(layout, owner, enabled=True):
    col = layout.column(align=True)
    col.active = enabled
    for key in P.DEFAULTS:
        col.prop(owner, key, slider=True)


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
        box.label(text='Defaults (every bone)', icon='PREFERENCES')
        _draw_params(box, scene.mocap_defaults)

        box = layout.box()
        box.label(text='Body groups', icon='GROUP_BONE')
        for name in GROUP_NAMES:
            g = getattr(scene.mocap_groups, name)
            sub = box.box()
            sub.prop(g, 'enabled', text=GROUP_LABELS[name])
            if g.enabled:
                _draw_params(sub, g)

        box = layout.box()
        box.label(text='Individual bones', icon='BONE_DATA')
        row = box.row()
        row.template_list('MOCAP_UL_overrides', '', scene, 'mocap_overrides',
                          scene, 'mocap_overrides_index', rows=4)
        col = row.column(align=True)
        col.operator(MOCAP_OT_add_override.bl_idname, icon='ADD', text='')
        col.operator(MOCAP_OT_remove_override.bl_idname, icon='REMOVE', text='')
        idx = scene.mocap_overrides_index
        if 0 <= idx < len(scene.mocap_overrides):
            _draw_params(box, scene.mocap_overrides[idx])
        else:
            box.label(text='Add a bone, then pick it from the list.')

        box = layout.box()
        box.label(text='Video (optional)', icon='FILE_MOVIE')
        box.prop(scene, 'mocap_video_use')
        if scene.mocap_video_use:
            box.prop(scene, 'mocap_video_path', text='Video')
            box.prop(scene, 'mocap_video_start', text='Trim start (seconds)')
            box.label(text='Sends still frames of a real person to the agent.')

        box = layout.box()
        box.label(text='Agent', icon='QUESTION')
        box.prop(scene, 'mocap_refine_quality', text='Quality')
        box.prop(scene, 'mocap_refine_prompt', text='')
        box.operator(MOCAP_OT_ask_agent.bl_idname, icon='OUTLINER_OB_LIGHT')
        if scene.mocap_refine_pending:
            box.label(text='Proposed changes:')
            for line in scene.mocap_refine_pending.split('\n'):
                box.label(text=line)
            row = box.row(align=True)
            row.operator(MOCAP_OT_apply_pending.bl_idname, icon='CHECKMARK')
            row.operator(MOCAP_OT_discard_pending.bl_idname, icon='X')


CLASSES = (
    MOCAP_PG_params, MOCAP_PG_group, MOCAP_PG_groups, MOCAP_PG_override,
    MOCAP_UL_overrides,
    MOCAP_OT_clean, MOCAP_OT_find_loop, MOCAP_OT_export_fbx,
    MOCAP_OT_add_override, MOCAP_OT_remove_override,
    MOCAP_OT_ask_agent, MOCAP_OT_apply_pending, MOCAP_OT_discard_pending,
    MOCAP_PT_panel,
)

SCENE_PROPS = ('mocap_refine_project', 'mocap_refine_prompt', 'mocap_refine_quality',
               'mocap_refine_pending', 'mocap_refine_mix', 'mocap_defaults', 'mocap_groups',
               'mocap_overrides', 'mocap_overrides_index',
               'mocap_video_use', 'mocap_video_path', 'mocap_video_start')


def register_props():
    S = bpy.types.Scene
    S.mocap_refine_project = StringProperty(name='Project folder', subtype='DIR_PATH', default='')
    S.mocap_refine_prompt = StringProperty(name='Prompt', default='',
                                           description='What to change, in plain words')
    S.mocap_refine_quality = EnumProperty(
        name='Quality',
        items=[('save', 'Save tokens', 'Smallest request'),
               ('balanced', 'Balanced', 'Medium detail'),
               ('best', 'Best quality', 'Full detail (default)')],
        default=agent.DEFAULT_QUALITY)
    S.mocap_refine_pending = StringProperty(default='')
    S.mocap_refine_mix = FloatProperty(
        name='Original / corrected', min=0.0, max=1.0, default=1.0,
        description='0 = original capture, 1 = fully corrected. Blends live.',
        update=_on_mix_update)
    S.mocap_defaults = PointerProperty(type=MOCAP_PG_params)
    S.mocap_groups = PointerProperty(type=MOCAP_PG_groups)
    S.mocap_overrides = CollectionProperty(type=MOCAP_PG_override)
    S.mocap_overrides_index = IntProperty(default=0)
    S.mocap_video_use = BoolProperty(
        name='Send video frames to the agent',
        description='Off by default. When on, still frames of the video are sent to Claude.',
        default=False)
    S.mocap_video_path = StringProperty(name='Video file', subtype='FILE_PATH', default='')
    S.mocap_video_start = FloatProperty(
        name='Trim start', min=0.0, default=0.0,
        description='Seconds into the video where the trimmed clip starts (as set in RGB MoCap)')


def unregister_props():
    for name in SCENE_PROPS:
        if hasattr(bpy.types.Scene, name):
            delattr(bpy.types.Scene, name)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    register_props()


def unregister():
    unregister_props()
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
