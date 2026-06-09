"""从 dictionary/{lang}/ 文件夹加载字典和歧义参考文件"""

from pathlib import Path


class DictionaryLoader:
    """按语言从 dictionary/ 子文件夹加载资源"""

    # 语言 → 字典文件名映射
    DICT_FILES = {
        "zh": "opencpop-extension.txt",
        "ja": "dictionary-ja.txt",
        "en": "ARPAbetPlus.txt",
        "zh-yue": "jyutping_dict.txt",
    }

    AMBIGUITY_FILE = "{lang}_ambiguity.txt"
    USUAL_WORDS_FILE = "{lang}_usual_words.txt"

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)

    def _get_lang_dir(self, language: str) -> Path:
        return self.base_dir / language

    def load_dictionary(self, language: str) -> dict:
        """加载词典 → {词: [[音节,...], ...]}"""
        if language not in self.DICT_FILES:
            raise ValueError(f"不支持的语言: {language}，支持: {list(self.DICT_FILES)}")
        dict_path = self._get_lang_dir(language) / self.DICT_FILES[language]
        if not dict_path.exists():
            raise FileNotFoundError(f"词典文件不存在: {dict_path}")
        d = {}
        with open(dict_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "\t" not in line:
                    continue
                word, reading = line.split("\t", 1)
                word = word.strip()
                reading = reading.strip()
                if reading:
                    d[word] = [reading]
        return d

    def load_ambiguity(self, language: str) -> str:
        """加载歧义参考文件内容"""
        path = self._get_lang_dir(language) / self.AMBIGUITY_FILE.format(lang=language)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()

    def load_usual_words(self, language: str) -> str:
        """加载常见词参考文件内容"""
        path = self._get_lang_dir(language) / self.USUAL_WORDS_FILE.format(lang=language)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8").strip()
