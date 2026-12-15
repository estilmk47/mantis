import os
import sys
import glob
import shutil
import time
from dataclasses import dataclass, field
from functools import partial

import cv2
import numpy as np
import torch
from torch.nn.functional import conv2d

from lucid_parser import _unpack_12p, _write_rgb


# The sensor carries a polarizer mosaic on top of a Bayer mosaic (the layout of
# Sony's Polarsens parts, e.g. IMX250MYR; measured from the raw data rather than
# taken from a datasheet).
# Every 2x2 block of pixels holds the four polarizer orientations, and every 2x2
# block of *those* blocks holds one RGGB Bayer quad, i.e. a 4x4 repeating unit:
#
#     [R090, R045, G090, G045]
#     [R135, R000, G135, G000]
#     [G090, G045, B090, B045]
#     [G135, G000, B135, B000]
#
# So de-interleaving with the offsets below leaves four half-resolution RGGB
# Bayer images, one per orientation.


# CONSTANTS
device = "cuda" if torch.cuda.is_available() else "cpu"

BT709 = torch.tensor(
    [
        [0.2126, 0.7152, 0.0722],
        [-0.1146, -0.3854, 0.5],
        [0.5, -0.4542, -0.0458],
    ],
    dtype=torch.float32,
    device=device,
)

RGB2YUV = BT709

MUNSELL_MAP_RGB = torch.tensor(
    [
        [201, 130, 134],
        [201, 130, 127],
        [201, 131, 118],
        [200, 133, 109],
        [197, 135, 100],
        [193, 137, 94],
        [187, 140, 86],
        [181, 143, 79],
        [173, 146, 75],
        [167, 149, 72],
        [160, 151, 73],
        [151, 154, 78],
        [141, 156, 85],
        [127, 159, 98],
        [115, 160, 110],
        [101, 162, 124],
        [92, 163, 134],
        [87, 163, 141],
        [82, 163, 148],
        [78, 163, 154],
        [73, 163, 162],
        [70, 162, 170],
        [70, 161, 177],
        [73, 160, 184],
        [82, 158, 189],
        [93, 156, 193],
        [104, 154, 195],
        [117, 151, 197],
        [128, 149, 198],
        [141, 145, 198],
        [152, 142, 196],
        [160, 140, 193],
        [168, 138, 189],
        [177, 135, 182],
        [183, 134, 176],
        [188, 132, 169],
        [193, 131, 160],
        [196, 130, 153],
        [198, 130, 146],
        [200, 130, 140],
        [201, 130, 134],
    ],
    dtype=torch.float32,
    device=device,
)

# WEIGHTS_FULL_POL = torch.load("weights_full_pol.pt")*(1/2**12)      # Convolution kernel weigths for demosaeicing unpacked raw files from 
# WEIGHTS_FULL_STO = torch.load("weights_full_stokes.pt")*(1/2**12)   # The input is 12 bit, so we simply normalize, we could do this anywhere in the beginning however it is easiest to do simply in the conv kernel
WEIGHTS_HALF_POL = torch.load("weights_half_pol.pt")*(1/2**12)
WEIGHTS_HALF_STO = torch.load("weights_half_stokes.pt")*(1/2**12)

# Output suffix -> value_range handed to the writers.
#   png       -> 16 bit, lossless
#   jpg/jpeg  -> 8 bit, lossy (previews only, not for measurements)
#   tif/tiff  -> None: float32, lossless, values stored unscaled and unclipped
OUTPUT_VALUE_RANGES = {"png": 65535, "jpg": 255, "jpeg": 255, "tif": None, "tiff": None}


# HELPER FUNCTIONS (CORE)
@torch.jit.script
def colormap(cmap: torch.Tensor, args: torch.Tensor) -> torch.Tensor:
    "args: float in [0, 1]"
    "cmap: n x 3"

    n = cmap.size(0)
    idx0 = (args * n).int() % n
    v0 = cmap[idx0]
    v1 = cmap[(idx0 + 1) % n]
    reminder = (args * n - idx0).unsqueeze(-1)
    return v0 * (1 - reminder) + v1 * reminder

@torch.jit.script
def rgb_to_y(rgb: torch.Tensor, mat: torch.Tensor = BT709) -> torch.Tensor:
    return torch.einsum("j,...j->...", mat[0], rgb)

@torch.jit.script
def dolp_aolp_to_rgb(
    dolp01: torch.Tensor, aolp01: torch.Tensor, cmap: torch.Tensor = MUNSELL_MAP_RGB
) -> torch.Tensor:
    return colormap(cmap, aolp01) * dolp01.unsqueeze(-1)

@torch.jit.script
def con_to_chanlast(data: torch.Tensor) -> torch.Tensor:
    assert data.is_contiguous()
    while data.ndim < 4:
        data = data.unsqueeze(0)
    return data.permute(0, 3, 1, 2).to(memory_format=torch.channels_last)

@torch.jit.script
def chanlast_to_con(data: torch.Tensor) -> torch.Tensor:
    assert data.is_contiguous(memory_format=torch.channels_last)
    return data.permute(0, 2, 3, 1).to(memory_format=torch.contiguous_format)

@torch.jit.script
def from_tile2d(data: torch.Tensor, shape_start: int) -> torch.Tensor:
    ss = shape_start
    return data.swapaxes(ss + 1, ss + 2).flatten(ss, ss + 1).flatten(ss + 1, ss + 2)

def torch_image_to_numpy_image(img: torch.Tensor, scale: float = 1.0) -> np.ndarray:
    """
    Tensor (any device/dtype), last dim = channels if present -> uint16 numpy array.
    Floats are multiplied by `scale` (e.g. 65535 for 0..1 data), rounded and clipped.
    """
    img = img.detach()
    if img.is_floating_point():
        img = (img * scale).round()
    img = img.clamp(0, 65535).to(torch.int32)    # int32: uint16 has patchy torch support
    return img.cpu().numpy().astype(np.uint16)

def _write_tiff(directory: str, filename: str, image: np.ndarray) -> None:
    """
    Write an RGB (or single channel) array as a lossless float32 TIFF.

    Values are stored as they are: no scaling, rounding or clipping, so signed
    data such as s1/s2 keeps its negative half. Compression is Adobe deflate
    with the floating-point predictor; both are lossless.
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext not in (".tif", ".tiff"):
        raise ValueError(f"_write_tiff needs a .tif/.tiff filename, got '{ext}'")

    out = np.asarray(image, dtype=np.float32)
    if out.ndim == 3 and out.shape[2] == 3:
        out = out[..., ::-1]  # RGB -> BGR for OpenCV (it stores RGB in the file)

    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, filename)
    params = [
        cv2.IMWRITE_TIFF_COMPRESSION, 8,  # 8 = Adobe deflate
        cv2.IMWRITE_TIFF_PREDICTOR, 3,    # 3 = floating-point predictor
    ]
    if not cv2.imwrite(path, np.ascontiguousarray(out), params):
        raise IOError(f"cv2.imwrite failed for {path}")

def _write_image(directory: str, filename: str, image: np.ndarray, value_range: int | None) -> None:
    """Dispatch to _write_tiff (value_range None) or _write_rgb (png/jpg)."""
    if value_range is None:
        _write_tiff(directory, filename, image)
    else:
        _write_rgb(directory, filename, image, value_range=value_range)

def _to_output_array(img: torch.Tensor, value_range: int | None) -> np.ndarray:
    """
    Float tensor -> numpy array for _write_image.
    value_range None (TIFF): float32, unchanged. Otherwise: scaled by value_range,
    rounded and clipped to uint16 (see torch_image_to_numpy_image).
    """
    if value_range is None:
        return img.detach().to(torch.float32).cpu().numpy()
    return torch_image_to_numpy_image(img, scale=value_range)

def _offset_signed_stokes(stokes: torch.Tensor) -> torch.Tensor:
    """
    Offset-encode s1 and s2 for unsigned integer formats (png/jpg).

    stokes: (..., 3 rgb, 3 [s0, s1, s2]) normalized to the 12 bit full scale, so
    s0 is in [0, 1] and s1, s2 are in [-1, 1]. s0 is left alone; s1 and s2 are
    mapped to (s + 1) / 2, i.e. into [0, 1]. Undo with decode_offset_stokes.
    """
    out = stokes.clone()
    out[..., 1:] = (out[..., 1:] + 1) / 2
    return out

def decode_offset_stokes(image: np.ndarray, value_range: int) -> np.ndarray:
    """
    Read back an offset-encoded s1 or s2 png/jpg written by convert_raw:
    s = image / value_range * 2 - 1   (value_range 65535 for png, 255 for jpg).
    """
    return np.asarray(image, dtype=np.float32) / value_range * 2 - 1

def _restack_unpacked(img: torch.Tensor) -> torch.Tensor:
    """(H, W) mosaic -> (H/4, W/4, 16), channel = x0 + 2*y0 + 4*x1 + 8*y1."""
    H, W = img.shape
    assert H % 4 == 0 and W % 4 == 0
    return (
        img.to(torch.float32)                     # kernel outputs float; uint16 has limited torch op support
        .reshape(H // 4, 2, 2, W // 4, 2, 2)      # Y, y1, y0, X, x1, x0
        .permute(0, 3, 1, 4, 2, 5)                # Y, X, y1, x1, y0, x0
        .reshape(H // 4, W // 4, 16)
    )

STOKES_COMPONENTS = ("s0", "s1", "s2")                # order of the last dimension of the Stokes kernel output
ORIENTED_ANGLES = ("i090", "i045", "i135", "i000")    # order of the last dimension of the polarization kernel output

def _expected_outputs(
    output_path: str,
    out_name: str,
    cams: list[str],
    oriented_intensities: bool,
    stokes_components: tuple[str, ...],
    aolp: bool,
    dolp: bool,
    dolp_aolp: bool,
    color: bool,
) -> list[str]:
    """Every file convert_raw writes for one raw frame with the given (resolved) flags.

    Keep this in sync with the _write_image calls in convert_raw.
    """
    paths = []
    for cam in cams:
        cam_dir = os.path.join(output_path, cam)
        if oriented_intensities:
            for angle in ORIENTED_ANGLES:
                paths.append(os.path.join(cam_dir, "oriented_intensities", angle, out_name))
        for component in stokes_components:
            paths.append(os.path.join(cam_dir, "partial_stokes_vector", component, out_name))
        if color:
            paths.append(os.path.join(cam_dir, "color", out_name))
        if aolp:
            paths.append(os.path.join(cam_dir, "aolp", out_name))
        if dolp:
            paths.append(os.path.join(cam_dir, "dolp", out_name))
        if dolp_aolp:
            paths.append(os.path.join(cam_dir, "dolp_aolp", out_name))
    return paths

def _output_file_name(raw_path: str, output_name: str | None, suffix: str) -> str:
    """File name for one raw frame's outputs: '000123.raw' -> '0123.<suffix>', or output_name if given."""
    if output_name is not None:
        return f"{output_name}.{suffix}"
    stem = os.path.splitext(os.path.basename(raw_path))[0]
    # drop the first two characters of the original file name if both are
    # the character '0', otherwise throw an error
    if stem[:2] != "00":
        raise ValueError(
            f"Expected the file name {stem!r} to start with '00', "
            f"refusing to truncate it"
        )
    return f"{stem[2:]}.{suffix}"


# PROGRESS PRINTING (used by convert_raw when print_progress=True)
@dataclass
class _Progress:
    total: int                  # raw files in the run
    to_convert: int             # of those, frames that still need converting
    start: float = field(default_factory=time.perf_counter)
    converted: int = 0
    skipped: int = 0
    bytes_written: int = 0
    line_length: int = 0        # length of the last in-place line, to blank it out
    interactive: bool = field(default_factory=lambda: sys.stdout.isatty())

def _format_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"

def _format_size(n_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n_bytes < 1000:
            return f"{n_bytes:.0f} {unit}" if unit == "B" else f"{n_bytes:.1f} {unit}"
        n_bytes /= 1000
    return f"{n_bytes:.1f} TB"

def _missing_frame_numbers(raw_paths: list[str]) -> list[str]:
    """Frame numbers absent between the first and last numbered raw file (dropped frames)."""
    stems = [os.path.splitext(os.path.basename(p))[0] for p in raw_paths]
    numbered = [s for s in stems if s.isdigit()]
    if not numbered:
        return []
    width = len(numbered[0])
    present = {int(s) for s in numbered}
    return [f"{n:0{width}d}" for n in range(min(present), max(present) + 1) if n not in present]

def _print_header(
    input_path: str,
    output_path: str,
    raw_paths: list[str],
    cams: list[str],
    output_folders: list[str],
    suffix: str,
    value_range: int | None,
    overwrite: bool,
    already_done: int,
) -> None:
    """Describe the run before it starts: what is in the input folder and what will be written."""
    raw_bytes = sum(os.path.getsize(p) for p in raw_paths)
    first, last = os.path.basename(raw_paths[0]), os.path.basename(raw_paths[-1])
    missing = _missing_frame_numbers(raw_paths)
    depth = {65535: "16 bit", 255: "8 bit", None: "float32"}[value_range]
    dev = f"cuda ({torch.cuda.get_device_name(0)})" if device == "cuda" else "cpu"

    print(f"Converting {len(raw_paths)} raw file(s)")
    print(f"  input    {input_path}  ({_format_size(raw_bytes)}, {first} .. {last})")
    if missing:
        shown = ", ".join(missing[:10]) + (f", ... (+{len(missing) - 10} more)" if len(missing) > 10 else "")
        print(f"  gaps     {len(missing)} missing frame number(s): {shown}")
    print(f"  output   {output_path}")
    print(f"  cameras  {', '.join(cams)}")
    print(f"  outputs  {', '.join(output_folders) or 'none'}  ({depth} {suffix})")
    print(f"  device   {dev}")
    if overwrite:
        print(f"  mode     overwrite: all {len(raw_paths)} frame(s) are converted")
    else:
        print(f"  resume   {already_done} frame(s) already done, {len(raw_paths) - already_done} to convert")

def _print_frame_progress(progress: _Progress, index: int, raw_path: str) -> None:
    """Report frame `index` (1-based) as handled. Call after updating progress.converted/skipped."""
    last = index == progress.total
    # Redirected output (log file): no in-place updates, one line roughly every 5 %.
    if not progress.interactive and not last and index % max(1, progress.total // 20):
        return

    elapsed = time.perf_counter() - progress.start
    rate = progress.converted / elapsed if progress.converted and elapsed > 0 else 0.0
    remaining = max(progress.to_convert - progress.converted, 0)
    eta = _format_duration(remaining / rate) if rate else "--:--"

    written = _format_size(progress.bytes_written)
    if progress.converted:
        estimate = progress.bytes_written / progress.converted * progress.to_convert
        written += f" (~{_format_size(estimate)} total)"

    bar_width = 25
    filled = bar_width * index // progress.total
    bar = "#" * filled + "-" * (bar_width - filled)
    width = len(str(progress.total))
    line = (
        f"  [{bar}] {100 * index / progress.total:5.1f}%  {index:>{width}}/{progress.total}  "
        f"{os.path.basename(raw_path)}  {_format_duration(elapsed)} elapsed  ETA {eta}  "
        f"{rate:.2f} frames/s  {written}"
    )
    if progress.skipped:
        line += f"  skipped {progress.skipped}"

    if progress.interactive:
        print("\r" + line.ljust(progress.line_length), end="\n" if last else "", flush=True)
        progress.line_length = len(line)
    else:
        print(line, flush=True)

def _print_summary(progress: _Progress, output_path: str) -> None:
    elapsed = time.perf_counter() - progress.start
    per_frame = f", {elapsed / progress.converted:.2f} s/frame" if progress.converted else ""
    print(
        f"Done in {_format_duration(elapsed)}{per_frame}: {progress.converted} converted, "
        f"{progress.skipped} skipped, {_format_size(progress.bytes_written)} written to {output_path}"
    )

# SHELL SCRIPT
def convert_raw(
    input_path: str,
    output_path: str,
    output_name: str | None = None,
    output_suffix: str = "png",
    cam0: bool = True,
    cam1: bool = True,
    oriented_intensities: bool = False,
    stokes_vector: bool = True,
    dolp_aolp: bool = False,
    color: bool = False,
    overwrite: bool = False,
    s0: bool = False,
    s1: bool = False,
    s2: bool = False,
    aolp: bool = False,
    dolp: bool = False,
    print_progress: bool = False,
):
    """
    print_progress: print a summary of the input folder (frame count, size, dropped
    frames, frames already done) and what will be written, then a live progress
    line (bar, ETA, frames/s, disk written) and a final summary.

    Output flags (each output lands in camX/<folder>/<frame>.<suffix>):
      oriented_intensities  oriented_intensities/{i090,i045,i135,i000}/
      stokes_vector         shorthand for s0 + s1 + s2
      s0, s1, s2            partial_stokes_vector/{s0,s1,s2}/   (each on its own)
      dolp_aolp             dolp_aolp/  (colour embedding only; set aolp/dolp to also get those)
      aolp, dolp            aolp/, dolp/   (each on its own)
      color                 color/  (s0 with a per-frame, per-camera exposure gain; not for stereo)

    output_suffix (applies to every output, the dolp_aolp embedding included):
      png        16 bit lossless. Signed s1/s2 are offset-encoded as (s + 1) / 2
                 (decode with decode_offset_stokes); everything else is in [0, 1].
      jpg/jpeg   8 bit lossy, same encoding as png. Previews only.
      tif/tiff   float32 lossless, values unscaled: intensities/s0/aolp/dolp/embedding
                 in [0, 1] (raw ADU = value * 4096), s1/s2 signed in [-1, 1].
    aolp in [0, 1] maps to angle = (aolp * 2 - 1) * 90 degrees, so 0 and 1 are the same angle.
    """
    cams = [(name, i) for i, (name, enabled) in enumerate((("cam0", cam0), ("cam1", cam1))) if enabled]
    if not cams:
        return

    # Resolve the shorthand flags into one set of per-output decisions.
    stokes_components = tuple(
        c for c, enabled in zip(STOKES_COMPONENTS, (s0, s1, s2)) if stokes_vector or enabled
    )
    need_polarization = aolp or dolp or dolp_aolp
    need_stokes = bool(stokes_components) or need_polarization or color

    RES = (2448, 2048)
    res_x, res_y = RES
    frame_bytes = (res_x * res_y * 3) // 2 # 12-bit depth
    suffix = output_suffix.lstrip(".").lower()
    if suffix not in OUTPUT_VALUE_RANGES:
        raise ValueError(
            f"Unsupported output_suffix {output_suffix!r}, use one of {sorted(OUTPUT_VALUE_RANGES)}"
        )
    value_range = OUTPUT_VALUE_RANGES[suffix]   # None -> float32 TIFF

    # Collect the raw files to process.
    # input_path may be either a single .raw file or a folder containing .raw files.
    # Each raw file contains two images of equal size (2448 x 2048),
    # which are unravelled into cam0 (left) and cam1 (right).
    if os.path.isfile(input_path):
        if not input_path.lower().endswith(".raw"):
            raise ValueError(f"Input file is not a .raw file: {input_path}")
        raw_paths = [input_path]
    elif os.path.isdir(input_path):
        raw_paths = sorted(glob.glob(os.path.join(input_path, "*.raw")))
        if not raw_paths:
            raise FileNotFoundError(f"No .raw files found in {input_path}")
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    expected_outputs = partial(
        _expected_outputs,
        output_path,
        cams=[cam for cam, _ in cams],
        oriented_intensities=oriented_intensities,
        stokes_components=stokes_components,
        aolp=aolp,
        dolp=dolp,
        dolp_aolp=dolp_aolp,
        color=color,
    )

    def is_done(paths: list[str]) -> bool:
        return not overwrite and bool(paths) and all(os.path.exists(p) for p in paths)

    progress = None
    if print_progress:
        already_done = sum(
            is_done(expected_outputs(_output_file_name(p, output_name, suffix))) for p in raw_paths
        )
        output_folders = (
            (["oriented_intensities"] if oriented_intensities else [])
            + [f"partial_stokes_vector/{c}" for c in stokes_components]
            + (["color"] if color else [])
            + (["aolp"] if aolp else [])
            + (["dolp"] if dolp else [])
            + (["dolp_aolp"] if dolp_aolp else [])
        )
        _print_header(
            input_path, output_path, raw_paths,
            cams=[cam for cam, _ in cams],
            output_folders=output_folders,
            suffix=suffix,
            value_range=value_range,
            overwrite=overwrite,
            already_done=already_done,
        )
        progress = _Progress(total=len(raw_paths), to_convert=len(raw_paths) - already_done)

    for index, raw_path in enumerate(raw_paths, start=1):

        out_name = _output_file_name(raw_path, output_name, suffix)
        expected = expected_outputs(out_name)

        if is_done(expected):
            if progress:
                progress.skipped += 1
                _print_frame_progress(progress, index, raw_path)
            else:
                print(f"Skipping {raw_path}: all {len(expected)} output file(s) already exist")
            continue

        buffer = np.fromfile(raw_path, dtype=np.uint8)
        if buffer.size != 2 * frame_bytes:
            raise ValueError(
                f"{raw_path}: expected {2 * frame_bytes} bytes for two "
                f"{res_x}x{res_y} BayerRG12p frames, got {buffer.size}"
            )

        for cam, frame_index in cams:
            cam_dir = os.path.join(output_path, cam)
            start = frame_index * frame_bytes
            mosaic = _unpack_12p(buffer[start:start + frame_bytes], res_y, res_x)
            mosaic = _restack_unpacked(torch.from_numpy(mosaic).to(device))

            # We work with the data on the contiguous data-order format (NCHW), while the convolution wants the NHWC data format: NCHW -> NHWC, conv2d, NHWC -> NCHW.

            if oriented_intensities:
                oriented : torch.Tensor
                oriented = chanlast_to_con(conv2d(con_to_chanlast(mosaic), WEIGHTS_HALF_POL, padding=0))   # torch.Size([1, 508, 608, 48])
                oriented = oriented.unflatten(-1, (2, 2, 3, 4))                                             # torch.Size([1, 508, 608, 2, 2, 3, 4])
                oriented = from_tile2d(oriented, 1)                                                         # torch.Size([1, 1016, 1216, 3, 4])
                imgs = _to_output_array(oriented[0], value_range)   # (H, W, 3, 4), one transfer
                for i, angle in enumerate(ORIENTED_ANGLES):
                    _write_image(os.path.join(cam_dir, "oriented_intensities", angle), out_name, imgs[..., i], value_range)

            if not need_stokes:
                continue

            partial_stokes : torch.Tensor
            partial_stokes = chanlast_to_con(conv2d(con_to_chanlast(mosaic), WEIGHTS_HALF_STO, padding=0))
            partial_stokes = partial_stokes.unflatten(-1, (2, 2, 3, 3))
            partial_stokes = from_tile2d(partial_stokes, 1)   # (1, H, W, 3 rgb, 3 [s0, s1, s2]), s1/s2 signed

            if stokes_components:
                # TIFF keeps the signed floats; png/jpg can't hold negatives, so s1/s2 are offset-encoded.
                # [0] selects the first (and only) batch element; only the requested components are transferred.
                stokes_out = partial_stokes[0] if value_range is None else _offset_signed_stokes(partial_stokes[0])
                indices = [STOKES_COMPONENTS.index(c) for c in stokes_components]
                imgs = _to_output_array(stokes_out[..., indices], value_range)
                for k, component in enumerate(stokes_components):
                    _write_image(os.path.join(cam_dir, "partial_stokes_vector", component), out_name, imgs[..., k], value_range)

            if color:
                color_img = torch.clamp(partial_stokes[..., 0], 1e-6, 1)
                color_img *= 1.0 / torch.quantile(color_img, 0.95)
                _write_image(os.path.join(cam_dir, "color"), out_name, _to_output_array(color_img[0], value_range), value_range)

            if need_polarization:
                s0y = rgb_to_y(partial_stokes[..., 0])
                s1y = rgb_to_y(partial_stokes[..., 1])
                s2y = rgb_to_y(partial_stokes[..., 2])
                dolp_img = torch.clamp(torch.sqrt(s1y**2 + s2y**2) / s0y, 0, 1)
                aolp_img = (torch.arctan2(s2y, s1y) / torch.pi + 1) / 2
                if aolp:
                    _write_image(os.path.join(cam_dir, "aolp"), out_name, _to_output_array(aolp_img[0], value_range), value_range)
                if dolp:
                    _write_image(os.path.join(cam_dir, "dolp"), out_name, _to_output_array(dolp_img[0], value_range), value_range)
                if dolp_aolp:
                    embedding = dolp_aolp_to_rgb(dolp_img, aolp_img) / 255   # MUNSELL_MAP_RGB is on 0..255 -> [0, 1]
                    _write_image(os.path.join(cam_dir, "dolp_aolp"), out_name, _to_output_array(embedding[0], value_range), value_range)

        if progress:
            progress.converted += 1
            progress.bytes_written += sum(os.path.getsize(p) for p in expected)
            _print_frame_progress(progress, index, raw_path)
        elif len(raw_paths) > 1:
            print(f"{raw_path} -> {out_name}")

    if progress:
        _print_summary(progress, output_path)


def copy_metadata(input_path: str, output_path: str, overwrite: bool = False) -> None:
    """
    Copy the .json sidecar of every raw frame into <output_path>/meta_data/, next to cam0/ and cam1/.

    Each file holds one entry per camera (white balance ratio, timestamp, gain, exposure
    time, camera serial, ...). The content is copied unchanged, but the files are named like
    the images from convert_raw: 000123.json -> 0123.json belongs to 0123.png.
    overwrite=False keeps copies that already exist.
    """
    if not os.path.isdir(input_path):
        raise FileNotFoundError(f"Input folder does not exist: {input_path}")
    json_paths = sorted(glob.glob(os.path.join(input_path, "*.json")))
    if not json_paths:
        raise FileNotFoundError(f"No .json files found in {input_path}")

    metadata_dir = os.path.join(output_path, "meta_data")
    os.makedirs(metadata_dir, exist_ok=True)

    copied = 0
    for json_path in json_paths:
        target = os.path.join(metadata_dir, _output_file_name(json_path, None, "json"))
        if not overwrite and os.path.exists(target):
            continue
        shutil.copy2(json_path, target)   # copy2 keeps the original file timestamps
        copied += 1

    print(f"Metadata: {copied} copied, {len(json_paths) - copied} already there -> {metadata_dir}")


if __name__ == "__main__":
    # Choose which steps to run; they do not depend on each other.
    RUN_CONVERT_RAW = True
    RUN_COPY_METADATA = True

    # Stereo depth dataset: s0 + aolp + dolp + dolp_aolp embedding, both cameras, 16 bit lossless png.
    dates = ("2026-08-20",)
    times = ("10-33-37_images",) # "10-33-37_images", "10-40-55_images", "10-45-21_images"

    if RUN_CONVERT_RAW:
        for d in dates:
            for t in times:
                convert_raw(
                    input_path=f"./input/{d}/{t}/",
                    output_path=f"./output/{d}_{t}",
                    output_name=None,
                    output_suffix="png",
                    cam0=True,
                    cam1=True,
                    oriented_intensities=False,
                    stokes_vector=False,
                    s0=True,
                    s1=False,
                    s2=False,
                    dolp_aolp=True,    # dolp_aolp/ colour embedding only
                    aolp=True,         # aolp/
                    dolp=True,         # dolp/
                    color=False,
                    overwrite=False,   # re-running resumes: frames with all outputs present are skipped
                    print_progress=True,
                )

    if RUN_COPY_METADATA:
        for d in dates:
            for t in times:
                copy_metadata(
                    input_path=f"./input/{d}/{t}/",
                    output_path=f"./output/{d}_{t}",
                    overwrite=False,
                )

    # dates = ("2026-09-09-003",)
    # times = ("11-26-09_images",)

    # for date in dates:
    #     for time in times:
    #         convert_raw(
    #             input_path=f"./input/{date}/{time}/",
    #             output_path=f"./output/2026-09-09_{time}",
    #             output_name=None,
    #             output_suffix="jpg",
    #             cam0=True,
    #             cam1=True,
    #             oriented_intensities=False,
    #             stokes_vector=True,
    #             dolp_aolp=True,
    #             color=False,
    #             overwrite=True
    #         )
