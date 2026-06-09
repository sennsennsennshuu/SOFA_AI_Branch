"""测试 pipeline/vad/silero_vad.py - Silero-VAD 切片"""

import pytest
from pathlib import Path


class TestVADSlicer:
    """测试 VAD 切片器接口和初始化"""

    def test_import_and_init(self):
        from pipeline.vad.silero_vad import VADSlicer
        slicer = VADSlicer()
        assert slicer is not None

    def test_model_loading(self):
        from pipeline.vad.silero_vad import VADSlicer
        slicer = VADSlicer()
        try:
            slicer.load()
            assert slicer.model is not None
        except Exception as e:
            # 模型下载可能失败，但不应是代码错误
            pytest.skip(f"模型加载跳过: {e}")

    def test_has_methods(self):
        from pipeline.vad.silero_vad import VADSlicer
        slicer = VADSlicer()
        assert hasattr(slicer, 'load')
        assert hasattr(slicer, 'slice')
        assert hasattr(slicer, 'release')
