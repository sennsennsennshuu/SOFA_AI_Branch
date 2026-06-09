""".lab 文件生成器"""

from pathlib import Path


def generate_lab(
    token_candidates: list[dict],
    final_phonemes: list[list[str]],
    lab_path: Path,
) -> None:
    """
    生成 .lab 文件（纯音素序列，空格分隔）

    Args:
        token_candidates: [{"surface": str, "candidates": [[ph1,ph2], ...]}, ...]
        final_phonemes: 消歧后的最终音素列表，与 token_candidates 一一对应
        lab_path: 输出路径
    """
    all_phonemes = []
    for phones in final_phonemes:
        all_phonemes.extend(phones)
    content = " ".join(all_phonemes)
    lab_path.write_text(content, encoding="utf-8")
