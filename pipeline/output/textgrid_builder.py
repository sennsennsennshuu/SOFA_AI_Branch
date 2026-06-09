"""3-tier TextGrid 构建器（lyrics / words / phones）"""

from pathlib import Path


class TextGridBuilder:
    """
    从 SOFA 输出的 TextGrid 构建 3-tier TextGrid

    Tier 1 "lyrics"  — 原歌词文本（汉字/假名/英文单词）
    Tier 2 "words"   — 消歧后罗马音/拼音/ARPAbet 标注
    Tier 3 "phones"  — SOFA 对齐的逐音素时间边界
    """

    SILENCE_MARKS = {"", "AP", "SP", "pau", "sil", "<AP>", "<SP>"}

    def build(
        self,
        sofa_textgrid_path: Path,
        lyrics_tokens: list[dict],
        word_phoneme_map: list[dict],
        output_path: Path,
    ) -> None:
        """
        构建并保存 3-tier TextGrid

        Args:
            sofa_textgrid_path: SOFA infer.py 输出的 TextGrid 文件路径
            lyrics_tokens: 原歌词分词结果 [{"surface": "晴れ"}, ...]
            word_phoneme_map: 消歧后词→音素映射
                [{"surface": "晴れ", "phonemes": ["h","a","r","e"]}, ...]
            output_path: 保存路径
        """
        import tgt

        tg = tgt.read_textgrid(str(sofa_textgrid_path))

        # 找到 phones tier
        phone_tier = None
        for tier in tg.tiers:
            if "phone" in tier.name.lower():
                phone_tier = tier
                break
        if phone_tier is None:
            raise ValueError(f"找不到 phones tier: {sofa_textgrid_path}")

        # 过滤掉静音标记
        phone_intervals = [
            iv for iv in phone_tier
            if iv.text not in self.SILENCE_MARKS
        ]

        # 构建 lyrics 和 words tier
        lyrics_tier = tgt.IntervalTier(
            phone_tier.start_time, phone_tier.end_time, "lyrics"
        )
        words_tier = tgt.IntervalTier(
            phone_tier.start_time, phone_tier.end_time, "words"
        )

        phone_idx = 0
        for word_info in word_phoneme_map:
            n = len(word_info.get("phonemes", []))
            lyrics_text = word_info.get("lyrics", word_info.get("surface", ""))
            words_text = word_info.get("surface", "")

            # 收集该词对应的音素区间
            matched = []
            while len(matched) < n and phone_idx < len(phone_intervals):
                matched.append(phone_intervals[phone_idx])
                phone_idx += 1

            if not matched:
                continue

            start_time = matched[0].start_time
            end_time = matched[-1].end_time

            lyrics_tier.add_interval(tgt.Interval(start_time, end_time, lyrics_text))
            words_tier.add_interval(tgt.Interval(start_time, end_time, words_text))

        # 构建新 TextGrid
        new_tg = tgt.TextGrid()
        new_tg.add_tier(lyrics_tier)
        new_tg.add_tier(words_tier)
        new_tg.add_tier(phone_tier)

        tgt.write_to_file(new_tg, str(output_path), format="long")
