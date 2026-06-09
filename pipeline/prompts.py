"""LLM Prompt 模板常量"""

PROMPT_JA = """あなたは日本語歌詞のローマ字変換の専門家です。
以下の歌詞と各単語のローマ字候補をもとに、歌詞の文脈として最も自然な読みを一つ選んでください。

【常见歧义参考】
{ambiguity_text}

【常见词参考】
{usual_words_text}

【ルール】
- 各単語の音節をスペース区切り、単語間をカンマ区切りで出力する
- 余計な説明・記号・改行は一切出力しない
- 出力フォーマット例: h a r e, k you, w a

【歌詞】
{lyrics}

【候補】
{candidates}

【出力】"""

PROMPT_ZH = """你是中文歌词拼音标注专家。
根据以下歌词和每个字的拼音候选，结合歌词语境选择最准确的读音。
拼音不需要标注声调，只输出声母和韵母。

【常见多音字参考】
{ambiguity_text}

【常见词参考】
{usual_words_text}

【规则】
- 每个字的拼音音节用空格分隔，字之间用逗号分隔
- 不标声调，只写声母+韵母
- 只输出拼音序列，不输出任何说明、符号或换行
- 输出格式示例: zh ang, sh i, sh ei

【歌词】
{lyrics}

【候选】
{candidates}

【输出】"""

PROMPT_EN = """You are an expert in English lyrics phonetic annotation.
Based on the following lyrics and the ARPAbet phonetic candidates for each word, select the most accurate pronunciation in the context.

【Common ambiguity reference】
{ambiguity_text}

【Rules】
- Output ARPAbet phonemes space-separated per word, comma-separated between words
- No explanations, symbols, or line breaks
- Output format: HH AH0 L OW1, W ER1 L D

【Lyrics】
{lyrics}

【Candidates】
{candidates}

【Output】"""

PROMPT_ZH_YUE = """你是粤语歌词粤拼标注专家。
根据以下歌词和每个字的粤拼候选，结合歌词语境选择最准确的读音。

【常见多音字参考】
{ambiguity_text}

【规则】
- 每个字的粤拼音节用空格分隔，字之间用逗号分隔
- 只输出粤拼序列，不输出任何说明、符号或换行
- 输出格式示例: n go5, zung1 ji3

【歌词】
{lyrics}

【候选】
{candidates}

【输出】"""

# 语言 → Prompt 模板映射
PROMPTS = {
    "ja": PROMPT_JA,
    "zh": PROMPT_ZH,
    "en": PROMPT_EN,
    "zh-yue": PROMPT_ZH_YUE,
}
