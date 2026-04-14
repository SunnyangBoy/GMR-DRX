import numpy as np
from scipy.spatial.transform import Rotation as R

import general_motion_retargeting.utils.lafan_vendor.utils as utils
from general_motion_retargeting.utils.lafan_vendor.extract import read_bvh


def _ensure_quat_continuity(quats):
    """Ensure quaternion continuity across frames by flipping signs where needed.

    q and -q represent the same rotation, but a sign flip between adjacent frames
    causes IK solvers to interpret it as a ~360° jump, producing violent twitches.

    Args:
        quats: np.ndarray of shape (num_frames, 4), scalar-first quaternions.
    Returns:
        np.ndarray with sign-corrected quaternions.
    """
    result = quats.copy()
    for i in range(1, len(result)):
        if np.dot(result[i], result[i - 1]) < 0:
            result[i] = -result[i]
    return result


def load_bvh_file(bvh_file, format="lafan1"):
    """
    Must return a dictionary with the following structure:
    {
        "Hips": (position, orientation),
        "Spine": (position, orientation),
        ...
    }
    """
    data = read_bvh(bvh_file)
    global_data = utils.quat_fk(data.quats, data.pos, data.parents)

    rotation_matrix = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
    rotation_quat = R.from_matrix(rotation_matrix).as_quat(scalar_first=True)

    num_frames = data.pos.shape[0]
    num_bones = len(data.bones)

    # Compute all orientations and positions first
    all_orientations = np.zeros((num_frames, num_bones, 4))
    all_positions = np.zeros((num_frames, num_bones, 3))
    for frame in range(num_frames):
        for i in range(num_bones):
            all_orientations[frame, i] = utils.quat_mul(rotation_quat, global_data[0][frame, i])
            all_positions[frame, i] = global_data[1][frame, i] @ rotation_matrix.T / 100  # cm to m

    # Fix quaternion sign flips per bone across all frames
    for i in range(num_bones):
        all_orientations[:, i, :] = _ensure_quat_continuity(all_orientations[:, i, :])

    # Build per-frame dicts
    frames = []
    for frame in range(num_frames):
        result = {}
        for i, bone in enumerate(data.bones):
            result[bone] = [all_positions[frame, i], all_orientations[frame, i]]

        if format == "lafan1":
            # Add modified foot pose
            result["LeftFootMod"] = [result["LeftFoot"][0], result["LeftToe"][1]]
            result["RightFootMod"] = [result["RightFoot"][0], result["RightToe"][1]]
        elif format == "nokov":
            result["LeftFootMod"] = [result["LeftFoot"][0], result["LeftToeBase"][1]]
            result["RightFootMod"] = [result["RightFoot"][0], result["RightToeBase"][1]]
        else:
            raise ValueError(f"Invalid format: {format}")

        frames.append(result)

    # human_height = result["Head"][0][2] - min(result["LeftFootMod"][0][2], result["RightFootMod"][0][2])
    # human_height = human_height + 0.2  # cm to m
    human_height = 1.75  # cm to m

    return frames, human_height


