"""日语 MeCab 分词器 (使用 fugashi)"""


def tokenize(text: str) -> list[dict]:
    """
    日语 MeCab 分词
    返回: [{"surface": "単語", "reading": "ローマ字読み"}, ...]
    """
    try:
        import fugashi
        tagger = fugashi.Tagger()
        tokens = []
        for word in tagger(text):
            feat = word.feature
            reading = ""
            # Prefer pron (pronunciation) over kana for cleaner romaji conversion
            if hasattr(feat, 'pron') and feat.pron:
                reading = feat.pron
            elif hasattr(feat, 'kana') and feat.kana:
                reading = feat.kana
            tokens.append({"surface": word.surface, "reading": reading})
        return tokens
    except ImportError:
        # fallback: 简单按字符切分（日语汉字假名混合）
        tokens = []
        import re
        for ch in text:
            if ch.strip():
                tokens.append({"surface": ch, "reading": ch})
        return tokens
