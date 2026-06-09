"""NiceGUI lyrics converter page — /lrc"""
from pathlib import Path
import re
from nicegui import ui, run
from lrc_converter.converter import (
    parse_lrc, parse_srt, parse_vtt, parse_krc,
    to_lrc, to_srt, to_vtt, lyrics_to_lab,
    detect_format, convert, krc_to_text, PARSERS,
)

# Project root for reliable path resolution in threads
_PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ── DiffSinger-standard G2P for lyrics → .lab ──

def _strip_tones(ph_str: str) -> str:
    """Remove tone digits from pinyin/jyutping (e.g. 'zhong1' → 'zhong', 'si1' → 'si')."""
    return re.sub(r'\d+', '', ph_str)


# Full Hiragana/Katakana → Romaji mapping (Hepburn)
_KANA_TO_ROMAJI = {
    # hiragana
    'あ':'a','い':'i','う':'u','え':'e','お':'o',
    'か':'ka','き':'ki','く':'ku','け':'ke','こ':'ko',
    'さ':'sa','し':'shi','す':'su','せ':'se','そ':'so',
    'た':'ta','ち':'chi','つ':'tsu','て':'te','と':'to',
    'な':'na','に':'ni','ぬ':'nu','ね':'ne','の':'no',
    'は':'ha','ひ':'hi','ふ':'fu','へ':'he','ほ':'ho',
    'ま':'ma','み':'mi','む':'mu','め':'me','も':'mo',
    'や':'ya','ゆ':'yu','よ':'yo',
    'ら':'ra','り':'ri','る':'ru','れ':'re','ろ':'ro',
    'わ':'wa','を':'o','ん':'n',
    'が':'ga','ぎ':'gi','ぐ':'gu','げ':'ge','ご':'go',
    'ざ':'za','じ':'ji','ず':'zu','ぜ':'ze','ぞ':'zo',
    'だ':'da','ぢ':'ji','づ':'zu','で':'de','ど':'do',
    'ば':'ba','び':'bi','ぶ':'bu','べ':'be','ぼ':'bo',
    'ぱ':'pa','ぴ':'pi','ぷ':'pu','ぺ':'pe','ぽ':'po',
    'きゃ':'kya','きゅ':'kyu','きょ':'kyo',
    'しゃ':'sha','しゅ':'shu','しょ':'sho',
    'ちゃ':'cha','ちゅ':'chu','ちょ':'cho',
    'にゃ':'nya','にゅ':'nyu','にょ':'nyo',
    'ひゃ':'hya','ひゅ':'hyu','ひょ':'hyo',
    'みゃ':'mya','みゅ':'myu','みょ':'myo',
    'りゃ':'rya','りゅ':'ryu','りょ':'ryo',
    'ぎゃ':'gya','ぎゅ':'gyu','ぎょ':'gyo',
    'じゃ':'ja','じゅ':'ju','じょ':'jo',
    'びゃ':'bya','びゅ':'byu','びょ':'byo',
    'ぴゃ':'pya','ぴゅ':'pyu','ぴょ':'pyo',
    'っ':'',  # small tsu: geminate next consonant
    'ゃ':'ya','ゅ':'yu','ょ':'yo','ぁ':'a','ぃ':'i','ぅ':'u','ぇ':'e','ぉ':'o',
    # katakana
    'ア':'a','イ':'i','ウ':'u','エ':'e','オ':'o',
    'カ':'ka','キ':'ki','ク':'ku','ケ':'ke','コ':'ko',
    'サ':'sa','シ':'shi','ス':'su','セ':'se','ソ':'so',
    'タ':'ta','チ':'chi','ツ':'tsu','テ':'te','ト':'to',
    'ナ':'na','ニ':'ni','ヌ':'nu','ネ':'ne','ノ':'no',
    'ハ':'ha','ヒ':'hi','フ':'fu','ヘ':'he','ホ':'ho',
    'マ':'ma','ミ':'mi','ム':'mu','メ':'me','モ':'mo',
    'ヤ':'ya','ユ':'yu','ヨ':'yo',
    'ラ':'ra','リ':'ri','ル':'ru','レ':'re','ロ':'ro',
    'ワ':'wa','ヲ':'o','ン':'n',
    'ガ':'ga','ギ':'gi','グ':'gu','ゲ':'ge','ゴ':'go',
    'ザ':'za','ジ':'ji','ズ':'zu','ゼ':'ze','ゾ':'zo',
    'ダ':'da','ヂ':'ji','ヅ':'zu','デ':'de','ド':'do',
    'バ':'ba','ビ':'bi','ブ':'bu','ベ':'be','ボ':'bo',
    'パ':'pa','ピ':'pi','プ':'pu','ペ':'pe','ポ':'po',
    'キャ':'kya','キュ':'kyu','キョ':'kyo',
    'シャ':'sha','シュ':'shu','ショ':'sho',
    'チャ':'cha','チュ':'chu','チョ':'cho',
    'ニャ':'nya','ニュ':'nyu','ニョ':'nyo',
    'ヒャ':'hya','ヒュ':'hyu','ヒョ':'hyo',
    'ミャ':'mya','ミュ':'myu','ミョ':'myo',
    'リャ':'rya','リュ':'ryu','リョ':'ryo',
    'ギャ':'gya','ギュ':'gyu','ギョ':'gyo',
    'ジャ':'ja','ジュ':'ju','ジョ':'jo',
    'ビャ':'bya','ビュ':'byu','ビョ':'byo',
    'ピャ':'pya','ピュ':'pyu','ピョ':'pyo',
    'ッ':'','ャ':'ya','ュ':'yu','ョ':'yo','ァ':'a','ィ':'i','ゥ':'u','ェ':'e','ォ':'o',
    'ー':'',  # long vowel mark
}

# 2-char lookup first, then 1-char
_KANA_KEYS_2 = sorted([k for k in _KANA_TO_ROMAJI if len(k) == 2], key=len, reverse=True)
_KANA_KEYS_1 = [k for k in _KANA_TO_ROMAJI if len(k) == 1]


def _kana_to_romaji(kana_text: str) -> str:
    """Convert Katakana/Hiragana string to Hepburn romaji."""
    result = []
    i = 0
    while i < len(kana_text):
        matched = False
        # Try 2-char match first (combo kana like キャ, シャ)
        for key in _KANA_KEYS_2:
            if kana_text[i:i+2] == key:
                roma = _KANA_TO_ROMAJI[key]
                if roma:  # skip empty (small tsu, long vowel)
                    # geminate consonant: ッ followed by consonant → double it
                    if key in ('っ','ッ'):
                        pass  # handled below
                    else:
                        result.append(roma)
                elif key in ('っ','ッ'):
                    # look ahead for gemination
                    pass  # small tsu merges into next consonant start
                i += 2
                matched = True
                break
        if not matched:
            ch = kana_text[i]
            roma = _KANA_TO_ROMAJI.get(ch, ch)
            if roma:
                result.append(roma)
            i += 1
    return ''.join(result)


def _char_to_phonemes(ch: str, dictionary: dict, reading: str) -> list[str]:
    """Map a single character to phoneme list. Priority: dict[char] > reading > char."""
    # Strategy 1: exact character match in dictionary
    if ch in dictionary:
        reading_raw = dictionary[ch]
        if isinstance(reading_raw, list):
            reading_raw = reading_raw[0]
        parts = _strip_tones(reading_raw).split()
        if parts:
            return parts

    # Strategy 2: convert reading to romaji, then look up in dict
    if reading:
        # If reading is kana (katakana/hiragana), convert to romaji first
        is_kana = any('\u3040' <= c <= '\u30ff' for c in reading)
        lookup_key = _strip_tones(_kana_to_romaji(reading)) if is_kana else _strip_tones(reading)

        result = []
        for part in lookup_key.split() if ' ' in lookup_key else [lookup_key]:
            # Try matching romaji in dictionary
            if part in dictionary:
                dr = dictionary[part]
                if isinstance(dr, list):
                    dr = dr[0]
                result.extend(_strip_tones(dr).split())
            elif part.lower() in dictionary:
                dr = dictionary[part.lower()]
                if isinstance(dr, list):
                    dr = dr[0]
                result.extend(_strip_tones(dr).split())
            else:
                # Split romaji into individual phoneme units (a, i, u, e, o, ka, ki, ...)
                sub_phonemes = _split_romaji_to_phonemes(part, dictionary)
                result.extend(sub_phonemes)
        if result:
            return result

    return [ch]


def _split_romaji_to_phonemes(romaji: str, dictionary: dict) -> list[str]:
    """Split romaji string into individual phonemes using dictionary as reference."""
    if not romaji:
        return []
    # Try longest match in dict
    i = 0
    result = []
    while i < len(romaji):
        matched = False
        for length in range(min(4, len(romaji) - i), 0, -1):
            sub = romaji[i:i+length].lower()
            if sub in dictionary:
                dr = dictionary[sub]
                if isinstance(dr, list):
                    dr = dr[0]
                result.extend(_strip_tones(dr).split())
                i += length
                matched = True
                break
        if not matched:
            # Append single char as-is
            result.append(romaji[i])
            i += 1
    return result


def _strip_punctuation(text: str) -> str:
    """Remove Chinese/English punctuation, keep characters for G2P."""
    return re.sub(r'[，。！？、；：""''（）…—\-,\.!\?;:"\'\(\)]', '', text)


def _phoneme_lab(lines: list, language: str) -> str:
    """Convert lyric lines to DiffSinger-standard phoneme .lab (space-separated, no tones)."""
    if not lines:
        return ""
    if language == "zh":
        from pipeline.tokenizer.cn_tokenizer import tokenize
    elif language == "ja":
        from pipeline.tokenizer.ja_tokenizer import tokenize
    elif language == "en":
        from pipeline.tokenizer.en_tokenizer import tokenize
    elif language == "zh-yue":
        from pipeline.tokenizer.zh_yue_tokenizer import tokenize
    else:
        return f"# 不支持的语言: {language}"
    from pipeline.dictionary.loader import DictionaryLoader
    dloader = DictionaryLoader(_PROJECT_ROOT / "dictionary")
    try:
        dictionary = dloader.load_dictionary(language)
    except FileNotFoundError:
        dictionary = {}
    phoneme_lines = []
    for line_obj in lines:
        txt = (line_obj.text if hasattr(line_obj, "text") else str(line_obj)).strip()
        if not txt:
            continue
        txt_clean = _strip_punctuation(txt)
        if not txt_clean:
            continue
        try:
            tokens = tokenize(txt_clean)
        except Exception:
            tokens = _fallback_tokenize(txt_clean, language)
        all_ph = []
        for tok in tokens:
            surface = tok["surface"]
            reading = tok.get("reading", "")
            phonemes = _char_to_phonemes(surface, dictionary, reading)
            all_ph.extend(phonemes)
        if all_ph:
            phoneme_lines.append(" ".join(all_ph))
    return "\n".join(phoneme_lines)


def _fallback_tokenize(text: str, language: str) -> list[dict]:
    """Minimal tokenizer when language-specific one fails."""
    results = []
    if language in ("zh", "zh-yue"):
        for ch in text:
            if '\u4e00' <= ch <= '\u9fff' or '\u3400' <= ch <= '\u4dbf':
                results.append({"surface": ch, "reading": ""})
            elif ch.isalpha():
                results.append({"surface": ch, "reading": ""})
    elif language == "ja":
        import re as _re
        parts = _re.findall(r'[\u3000-\u9fff\u3040-\u309f\u30a0-\u30ff]+|[a-zA-Z]+|\S', text)
        for p in parts:
            results.append({"surface": p, "reading": ""})
    elif language == "en":
        import re as _re
        parts = _re.findall(r"[a-zA-Z']+", text)
        for p in parts:
            results.append({"surface": p, "reading": ""})
    return results


# ── Page ──

_LANG_MAP = {"zh":"中文","ja":"日语","en":"英语","zh-yue":"粤语"}
_LANG_REV = {v:k for k,v in _LANG_MAP.items()}

def lrc_page(state: dict):
    """Render the lyrics converter page."""
    from webUI import _hd, _sb
    import html as _html
    _hd(); _sb()

    output_dir = state.get("output_dir")
    show_preview = state.get("_lrc_preview", "")

    with ui.column().classes("p-4"):
        ui.label("歌词文件转换").classes("text-xl font-bold")

        # Input: file path
        ui.label("源文件 (支持 .lrc / .srt / .vtt / .krc)").classes("text-sm text-gray-500")
        saved_path = state.get("_lrc_path", "")
        fp = ui.input("文件路径", value=saved_path,
                      placeholder="C:\\path\\to\\lyrics.krc").classes("w-full")
        fp.on("change", lambda e: state.update(_lrc_path=e.value))

        # Show file existence warning
        if saved_path:
            p = Path(saved_path)
            if not p.exists():
                ui.label(f"⚠ 文件不存在: {saved_path}").classes("text-xs text-yellow-500")

        # Language + target format
        with ui.row().classes("gap-2 mt-2"):
            cur_lang = state.get("language", "zh")
            lang_sel = ui.select(list(_LANG_MAP.values()), value=_LANG_MAP.get(cur_lang, "中文"),
                                 label="语言", on_change=lambda e: state.update(language=_LANG_REV.get(e.value, "zh"))).classes("w-32")
            ui.label("目标格式:").classes("text-sm self-center")
            target = ui.toggle(["LRC", "SRT", "VTT", "LAB"], value="LRC")

        # Convert button
        ui.button("解析并预览", on_click=lambda: _parse_file(fp.value, target.value.lower(), state, preview, _LANG_REV.get(lang_sel.value, "zh")))

        # Preview area
        ui.separator()
        ui.label("预览").classes("text-sm font-bold")
        preview_html = _html.escape(show_preview) if show_preview else '请选择文件并点击「解析并预览」'
        preview = ui.html(
            f'<pre style="background:#fff;color:#222;padding:12px;border:1px solid #ddd;'
            f'border-radius:4px;max-height:24rem;overflow:auto;font-size:13px;'
            f'white-space:pre-wrap;word-break:break-all">{preview_html}</pre>'
        ).classes("w-full")

        # Save button
        async def _save():
            fmt = target.value.lower()
            text = state.get("_lrc_preview", "")
            out_dir = output_dir
            if not out_dir or not text:
                ui.notify("请先解析文件", type="warning"); return
            out_path = Path(out_dir) / fmt
            out_path.mkdir(parents=True, exist_ok=True)
            src_name = Path(fp.value).stem if fp.value else "output"
            out_file = out_path / f"{src_name}.{fmt}"
            if fmt == "lab":
                out_file = out_path / f"{src_name}.lab"
            out_file.write_text(text, encoding='utf-8')
            ui.notify(f"已保存: {out_file}", type="positive")

        ui.button("保存到文件", on_click=_save).props("color=primary").classes("mt-2")


def _read_file(path_str: str) -> str:
    """Try multiple encodings to read a text file."""
    encodings = ['utf-8', 'utf-8-sig', 'shift_jis', 'cp932', 'gbk', 'gb2312', 'latin-1']
    p = Path(path_str.strip())
    for enc in encodings:
        try:
            return p.read_text(encoding=enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return p.read_text(encoding='utf-8', errors='replace')


async def _parse_file(path_str: str, fmt: str, state: dict, preview, language: str):
    """Parse the input file and update preview directly"""
    import html as _html
    if not path_str:
        ui.notify("请输入文件路径", type="warning"); return
    p = Path(path_str.strip())
    if not p.exists():
        ui.notify("文件不存在", type="warning"); return

    state["_lrc_path"] = path_str
    state["language"] = language
    preview.content = '<pre style="background:#fff;color:#222;padding:12px;border:1px solid #ddd;border-radius:4px;max-height:24rem;overflow:auto;font-size:13px;white-space:pre-wrap;word-break:break-all">正在解析...</pre>'

    def _do():
        try:
            raw_text = _read_file(path_str)
            src_fmt = detect_format(path_str)

            if src_fmt == "krc":
                raw_text = krc_to_text(path_str)

            if fmt == "lab":
                if src_fmt == "krc":
                    parsed_lines, _meta = parse_lrc(raw_text)
                elif src_fmt in PARSERS:
                    parsed_lines, _meta = PARSERS[src_fmt](raw_text)
                else:
                    result = f"不支持的文件格式: {src_fmt}"
                    state["_lrc_preview"] = result
                    state["_lrc_text"] = raw_text
                    return result

                n_lines_input = len(parsed_lines)
                n_empty = sum(1 for li in parsed_lines if not (li.text.strip() if hasattr(li, "text") else str(li).strip()))
                result = _phoneme_lab(parsed_lines, language)
                n_lines_out = len(result.splitlines()) if result.strip() else 0
                header = f"# 语言={language} 解析: {n_lines_input} 行歌词 → {n_lines_out} 行音素 (空行跳过了 {n_empty} 行)"
                result = f"{header}\n{result}"
            elif src_fmt in ("lrc", "srt", "vtt"):
                result = convert(raw_text, src_fmt, fmt)
            elif src_fmt == "krc":
                result = convert(raw_text, "lrc", fmt)
            else:
                result = f"不支持的文件格式: {src_fmt}"
        except Exception as ex:
            import traceback
            result = f"解析失败: {ex}\n{traceback.format_exc()}"

        state["_lrc_preview"] = result
        state["_lrc_text"] = raw_text
        return result

    result = await run.io_bound(_do)
    escaped = _html.escape(result)
    preview.content = f'<pre style="background:#fff;color:#222;padding:12px;border:1px solid #ddd;border-radius:4px;max-height:24rem;overflow:auto;font-size:13px;white-space:pre-wrap;word-break:break-all">{escaped}</pre>'
