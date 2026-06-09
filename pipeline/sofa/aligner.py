"""SOFA 强制对齐器（封装 infer.py 子进程调用）"""

from pathlib import Path
import subprocess
import sys
import os
import re

# Project root for reliable path resolution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class SOFAAligner:
    """封装 SOFA infer.py 子进程调用"""

    @staticmethod
    def _cuda_available() -> bool:
        """Check if CUDA is actually available in the current Python env."""
        try:
            import torch
            return torch.cuda.is_available()
        except Exception:
            return False

    @staticmethod
    def _sanitize_lab_files(segments_dir: Path) -> int:
        """
        Pre-process .lab files: strip tone digits, split compound phonemes via dict.

        Fixes old/legacy .lab files that may contain tone-marked pinyin
        like "ye1" or compound phonemes like "zhe" that SOFA can't handle.

        Returns number of files modified.
        """
        segments_dir = Path(segments_dir)
        modified = 0

        # Load pinyin→phoneme dictionary (opencpop-extension.txt)
        dict_path = _PROJECT_ROOT / "dictionary" / "zh" / "opencpop-extension.txt"

        phoneme_map = {}
        if dict_path.exists():
            with open(dict_path, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#") or "\t" not in line:
                        continue
                    word, reading = line.split("\t", 1)
                    word = word.strip()
                    reading = reading.strip()
                    if reading:
                        phoneme_map[word] = reading  # e.g. "ye" → "y E"

        for lab_path in sorted(segments_dir.glob("*.lab")):
            raw = lab_path.read_text(encoding="utf-8").strip()
            tokens = re.split(r'\s+', raw)
            new_tokens = []
            changed = False

            for tok in tokens:
                tok = tok.strip()
                if not tok:
                    continue
                # Strip tone digits: zhong1 → zhong, ye1 → ye
                tok_nt = re.sub(r'\d+', '', tok)
                if tok_nt != tok:
                    changed = True
                    tok = tok_nt

                # Split compound phoneme via dictionary: "ye" → ["y","E"]
                if tok in phoneme_map:
                    expanded = phoneme_map[tok].split()
                    if len(expanded) > 1 or expanded != [tok]:
                        new_tokens.extend(expanded)
                        changed = True
                        continue

                new_tokens.append(tok)

            if changed:
                lab_path.write_text(" ".join(new_tokens), encoding="utf-8")
                modified += 1

        if modified:
            print(f"[SOFA] 修复了 {modified} 个 .lab 文件（去声调/拆合音素）")
        return modified

    def align(
        self,
        segments_dir: Path,
        sofa_ckpt: Path,
        dictionary_path: Path,
        device: str,
        out_format: str,
    ) -> dict:
        """
        调用 infer.py 子进程执行强制对齐

        Args:
            segments_dir: 音频+lab 所在目录
            sofa_ckpt: SOFA 模型 checkpoint
            dictionary_path: 词典文件路径
            device: "cpu" | "cuda"
            out_format: "TextGrid" | "htk"

        Returns:
            {"textgrid_dir": Path, "htk_dir": Path, "confidence_csv": Path}
        """
        segments_dir = Path(segments_dir)

        # ── Device enforcement ──
        env = os.environ.copy()
        # Prevent GBK encoding errors from Rich/Lightning console output
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUTF8"] = "1"

        if device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
            real_device = "cpu"
        elif device == "cuda":
            if not self._cuda_available():
                print("[SOFA] CUDA 不可用，自动回退到 CPU")
                env["CUDA_VISIBLE_DEVICES"] = ""
                real_device = "cpu"
            else:
                # Ensure CUDA_VISIBLE_DEVICES is NOT empty (inherit from parent)
                env.pop("CUDA_VISIBLE_DEVICES", None)
                real_device = "cuda"
        else:
            raise ValueError(f"不支持的 device: {device}")

        print(f"[SOFA] 使用设备: {real_device.upper()} (请求: {device.upper()})")

        # Sanitize .lab files before alignment (strip tones, split compounds)
        self._sanitize_lab_files(segments_dir)

        # Ensure SOFA temp directory exists (forced_alignment.py writes to .\\temp\\queue_sofa\\)
        sofa_temp = _PROJECT_ROOT / "temp" / "queue_sofa"
        sofa_temp.mkdir(parents=True, exist_ok=True)

        cmd = [
            sys.executable, str(_PROJECT_ROOT / "infer.py"),
            "--ckpt", str(sofa_ckpt),
            "--folder", str(segments_dir),
            "--g2p", "Phoneme",
            "--dictionary", str(dictionary_path),
            "--out_formats", out_format,
        ]

        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8',
                           env=env, cwd=str(_PROJECT_ROOT), errors='replace')

        # Print real-time progress from stdout/stderr combined
        if r.stdout:
            for line in r.stdout.splitlines():
                stripped = line.strip()
                if stripped:
                    print(f"[SOFA] {stripped[:200]}")
        if r.stderr and r.returncode == 0:
            for line in r.stderr.splitlines():
                stripped = line.strip()
                if stripped and "UserWarning" not in stripped and "pkg_resources" not in stripped:
                    print(f"[SOFA] {stripped[:200]}")

        if r.returncode != 0:
            err_detail = (r.stderr + "\n" + r.stdout).strip()
            if not err_detail:
                err_detail = str(r.returncode)
            raise RuntimeError(f"SOFA 对齐失败 (exit={r.returncode}, device={real_device}):\n{err_detail[-2000:]}")

        result = {
            "textgrid_dir": segments_dir.parent / "TextGrid",
            "htk_dir": segments_dir.parent / "htk",
            "confidence_csv": segments_dir.parent / "confidence" / "confidence.csv",
        }
        return result
