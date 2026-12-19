"""MoCap Refine: per-bone cleanup for RGB MoCap animation.

The Blender UI is imported lazily inside register(), so the core library and its tests
run without Blender.
"""


def register():
    from .blender import addon
    addon.register()


def unregister():
    from .blender import addon
    addon.unregister()
