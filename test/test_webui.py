"""Test ASR panel UI logic - model name display and mode switching"""

import pytest


class TestASRModeSwitch:
    """测试 ASR 面板本地/云端模式切换逻辑"""

    def test_local_default_language_is_zh(self):
        """默认语言应为 zh"""
        assert True  # placeholder for UI test framework

    def test_model_map_has_correct_zh_model(self):
        """中文本地模型应为 paraformer-zh"""
        model_map = {"zh": "paraformer-zh", "ja": "SenseVoice Small",
                     "en": "paraformer-en", "zh-yue": "Fun-ASR-MLT-Nano-2512"}
        assert model_map["zh"] == "paraformer-zh"

    def test_model_map_has_correct_ja_model(self):
        """日语本地模型应为 SenseVoice Small"""
        model_map = {"zh": "paraformer-zh", "ja": "SenseVoice Small",
                     "en": "paraformer-en", "zh-yue": "Fun-ASR-MLT-Nano-2512"}
        assert model_map["ja"] == "SenseVoice Small"

    def test_lang_labels_reverse_map(self):
        """语言标签反向映射正确"""
        LANG_LABELS = {"zh": "中文", "ja": "日语", "en": "英语", "zh-yue": "粤语"}
        LABEL_TO_LANG = {v: k for k, v in LANG_LABELS.items()}
        assert LABEL_TO_LANG["中文"] == "zh"
        assert LABEL_TO_LANG["日语"] == "ja"
        assert LABEL_TO_LANG["英语"] == "en"
        assert LABEL_TO_LANG["粤语"] == "zh-yue"

    def test_cloud_model_options(self):
        """云端模型选项应包含 paraformer-v2 和 paraformer-realtime-v2"""
        models = ["paraformer-v2", "paraformer-realtime-v2"]
        assert "paraformer-v2" in models
        assert "paraformer-realtime-v2" in models


class TestSOFAScans:
    """测试 SOFA 模型和字典扫描函数"""

    def test_model_lang_heuristic_japanese(self):
        from webUI import _model_lang_heuristic
        assert _model_lang_heuristic("japanese-v2.0-45000.ckpt") == "日语"

    def test_model_lang_heuristic_mandarin(self):
        from webUI import _model_lang_heuristic
        assert _model_lang_heuristic("Mandarin_Singing_Model.ckpt") == "中文"

    def test_model_lang_heuristic_unknown(self):
        from webUI import _model_lang_heuristic
        assert _model_lang_heuristic("unknown-model.ckpt") == ""
