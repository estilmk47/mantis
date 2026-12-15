IMAGE_FOLDER = '2026-09-09_11-32-14_images'
CAM_FODLER = "cam0"
SUFFIX = "jpg"

RELATIVE_PATH_FROM_ROOT = f"../parser/output/{IMAGE_FOLDER}/{CAM_FODLER}/"

POLARIZATION_COMPONENTS = ('dolp', 'aolp', 'partial_stokes_vector/s0')
IMAGE_SEQUENCE_NODES = ('dolp_image_sequence_input', 'aolp_image_sequence_input', 's0_image_sequence_input')

# Scene frame the first file of every sequence is shown on.
SEQUENCE_START_FRAME = 1
# Set the scene's frame range to cover the longest sequence that was loaded.
SET_SCENE_FRAME_RANGE = True


import os

import bpy

def relative_to_abs_path(relative_path):
    """Resolve a path stated relative to the .blend file into an absolute one."""
    if not bpy.data.filepath:
        raise RuntimeError("The .blend file is unsaved, so there is nothing to resolve relative paths against.")
    return os.path.normpath(bpy.path.abspath("//" + relative_path))


def compositor_node_tree(scene):
    """The scene's compositor node tree, on Blender 5.x as well as 4.x and older."""
    tree = getattr(scene, "compositing_node_group", None)  # Blender 5.x
    if tree is None:
        tree = getattr(scene, "node_tree", None)  # Blender <= 4.x
    if tree is None:
        raise RuntimeError(f"Scene '{scene.name}' has no compositor node tree.")
    return tree


def sequence_frames(folder):
    """The zero-padded image files in *folder*, in playback order."""
    if not os.path.isdir(folder):
        raise RuntimeError(f"Folder does not exist: {folder}")
    frames = sorted(name for name in os.listdir(folder) if name.lower().endswith(f".{SUFFIX}"))
    if not frames:
        raise RuntimeError(f"No .{SUFFIX} frames found in {folder}")
    return frames


def load_sequence_into_node(node, folder, frames):
    """Point *node* at the image sequence *frames* inside *folder*."""
    # Stored blend-relative, the way the .blend already references these folders.
    first_frame = bpy.path.relpath(os.path.join(folder, frames[0]))

    image = node.image
    if image is None:
        image = bpy.data.images.load(first_frame)
        node.image = image
    else:
        # Re-use the existing datablock so its colour space and alpha settings survive.
        image.filepath = first_frame
    image.source = 'SEQUENCE'
    image.reload()

    # The compositor image node exposes the sequence settings directly; fall back to it
    # when there is no separate image user.
    image_user = getattr(node, "image_user", node)
    image_user.frame_duration = len(frames)
    image_user.frame_start = SEQUENCE_START_FRAME
    image_user.frame_offset = int(os.path.splitext(frames[0])[0]) - 1
    image_user.use_auto_refresh = True
    image_user.use_cyclic = False


def main():
    scene = bpy.context.scene
    tree = compositor_node_tree(scene)
    sequence_root = relative_to_abs_path(RELATIVE_PATH_FROM_ROOT)

    # Look everything up first, so a missing node or folder leaves the .blend untouched.
    sequences = []
    for component, node_name in zip(POLARIZATION_COMPONENTS, IMAGE_SEQUENCE_NODES):
        node = tree.nodes.get(node_name)
        if node is None:
            raise KeyError(f"No compositor node called '{node_name}' in scene '{scene.name}'.")
        folder = os.path.join(sequence_root, component)
        sequences.append((component, node, folder, sequence_frames(folder)))

    for component, node, folder, frames in sequences:
        load_sequence_into_node(node, folder, frames)
        print(f"{component}: {len(frames)} frame(s) -> node '{node.name}' ({frames[0]} .. {frames[-1]})")

    frame_counts = [len(frames) for _, _, _, frames in sequences]
    if len(set(frame_counts)) > 1:
        print(f"Warning: the sequences differ in length: {dict(zip(POLARIZATION_COMPONENTS, frame_counts))}")

    if SET_SCENE_FRAME_RANGE:
        scene.frame_start = SEQUENCE_START_FRAME
        scene.frame_end = SEQUENCE_START_FRAME + max(frame_counts) - 1
        print(f"Scene frame range: {scene.frame_start} - {scene.frame_end}")

    # Nudge the compositor so it re-evaluates with the new sequences.
    scene.frame_set(scene.frame_current)
    print(f"Loaded {len(sequences)} sequences from {sequence_root}")


if __name__ == "__main__":
    main()
