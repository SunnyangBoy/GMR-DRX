#!/usr/bin/env python3
"""使用 MuJoCo 将 URDF 转换为 MJCF(XML) 文件。

示例：
    python GMR/scripts/urdf_to_mjcf.py \
        --input ./robot.urdf \
        --output ./robot.xml

依赖：
    pip install mujoco

说明：
    - 该脚本依赖 MuJoCo 的 URDF 导入能力：先读取 URDF，再编译为模型，最后导出为 XML。
    - 如果 URDF 中引用了 mesh，请确保路径相对 input 文件可正确解析。
    - 导出的 XML 为 MuJoCo/MJCF 格式，而不是原始 URDF。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import mujoco as mj


def convert_urdf_to_mjcf(input_path: Path, output_path: Path) -> None:
    """将 URDF 文件转换为 MuJoCo XML(MJCF) 文件。"""
    input_path = input_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()

    if not input_path.exists():
        raise FileNotFoundError(f"URDF 文件不存在: {input_path}")

    if input_path.suffix.lower() != ".urdf":
        raise ValueError(f"输入文件不是 .urdf: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    model = mj.MjModel.from_xml_path(str(input_path))
    mj.mj_saveLastXML(str(output_path), model)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="使用 MuJoCo 将 URDF 转换为 MJCF(XML) 文件"
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        type=Path,
        help="输入 URDF 文件路径",
    )
    parser.add_argument(
        "-o",
        "--output",
        required=True,
        type=Path,
        help="输出 XML 文件路径",
    )
    return parser


def main() -> int:
    parser = build_argparser()
    args = parser.parse_args()

    try:
        convert_urdf_to_mjcf(args.input, args.output)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    print(f"[OK] 已生成 MuJoCo XML: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
