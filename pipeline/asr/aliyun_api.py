"""ASR Provider: 阿里云 Bailian fun-asr API"""

import json, os, ssl, urllib.request, time
from pathlib import Path
from pipeline.asr.base import BaseASRProvider

# ── SSL workaround for corporate proxies ──
_SSL_CTX = ssl.create_default_context()
_SSL_CTX.check_hostname = False
_SSL_CTX.verify_mode = ssl.CERT_NONE

# ── Retry with exponential backoff ──
def _retry(func, max_retries=5, base_delay=2.0):
    """Execute func with exponential backoff on HTTP 429 / 5xx."""
    for attempt in range(max_retries + 1):
        try:
            return func()
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                print(f"  [ASR] HTTP 429 (Too Many Requests)，{delay:.0f}s 后重试 ({attempt+1}/{max_retries})...")
                time.sleep(delay)
                continue
            raise
        except OSError as e:
            if attempt < max_retries:
                delay = base_delay * (2 ** attempt)
                print(f"  [ASR] 网络错误 ({e})，{delay:.0f}s 后重试 ({attempt+1}/{max_retries})...")
                time.sleep(delay)
                continue
            raise
    raise RuntimeError(f"已达最大重试次数 ({max_retries})")

# Patch urllib3/requests SSL globally (for dashscope SDK)
try:
    import urllib3; urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except ImportError: pass
try:
    ssl._create_default_https_context = ssl._create_unverified_context
except Exception: pass


class AliyunASRProvider(BaseASRProvider):
    """
    阿里云 Bailian fun-asr 文件转写

    支持语言: zh / ja / en / zh-yue
    """

    @property
    def has_builtin_vad(self) -> bool:
        return True

    def load(self, language: str, config: dict) -> None:
        import dashscope
        self.language = language
        self.api_key = config.get("api_key", "")
        self.model = config.get("model", "fun-asr")
        dashscope.api_key = self.api_key

    def transcribe(self, wav_path: Path) -> list[dict]:
        from http import HTTPStatus
        import dashscope
        from dashscope.audio.asr import Transcription

        # 1. Upload → OSS URL (try SDK first, raw HTTP fallback)
        oss_url = self._upload_file(str(wav_path.resolve()))

        # 2. Submit async transcription
        print(f"  [ASR] async_call file_urls=[{oss_url[:80]}...]")
        task = Transcription.async_call(
            model=self.model,
            file_urls=[oss_url],
            language_hints=[self.language] if self.language in ["zh", "en", "ja", "yue"] else None,
        )
        if task.output is None:
            raise RuntimeError(
                f"阿里云 ASR API 调用失败 (status={task.status_code}): {task.message}"
            )

        # 3. Wait for result
        result = Transcription.wait(task=task.output.task_id)
        if result.status_code != HTTPStatus.OK:
            raise RuntimeError(f"ASR API 错误: {result.message}")

        import json as _json
        print(f"  [ASR] full output: {_json.dumps(result.output, ensure_ascii=False)[:2000]}")

        # 4. Parse
        results_list = result.output.get("results", []) if result.output else []
        flat_sents = result.output.get("sentences", []) if result.output else []
        print(f"  [ASR] result: {len(results_list)} results, {len(flat_sents)} flat sentences")
        segments = []
        for ri, r in enumerate(results_list):
            sents = r.get("sentences", [])
            print(f"  [ASR] result[{ri}] → {len(sents)} sentences, keys={list(r.keys())[:10]}")
            # fun-asr returns transcription_url (with backticks) instead of inline sentences
            raw_turl = r.get("transcription_url", "")
            if not sents and raw_turl:
                turl = self._clean_url(raw_turl)
                print(f"  [ASR] result[{ri}] has transcription_url, fetching: {turl[:80]}...")
                try:
                    req2 = urllib.request.Request(
                        turl,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                    )
                    with urllib.request.urlopen(req2, timeout=30, context=_SSL_CTX) as resp2:
                        fetched = _json.loads(resp2.read().decode("utf-8"))
                    print(f"  [ASR] transcription result keys: {list(fetched.keys())[:10]}")
                    print(f"  [ASR] transcription raw: {_json.dumps(fetched, ensure_ascii=False)[:2000]}")
                    # fun-asr returns transcripts[].sentences[] with per-sentence timing
                    channel_objs = (
                        fetched.get("transcripts", []) or
                        [fetched]  # fallback: treat whole response as one channel
                    )
                    # Flatten: each channel → its nested sentences
                    raw_sents = []
                    for ch in channel_objs:
                        inner = ch.get("sentences", [])
                        if inner:
                            raw_sents.extend(inner)
                        elif ch.get("text"):
                            # channel has text but no sentences → use channel as one sentence
                            raw_sents.append(ch)

                    print(f"  [ASR] result[{ri}] fetched → {len(raw_sents)} sentences (from {len(channel_objs)} channels)")
                except Exception as e2:
                    print(f"  [ASR] result[{ri}] fetch failed: {e2}")
                    raw_sents = []
            else:
                raw_sents = sents  # inline result

            for s in raw_sents:
                text = s.get("text", "")
                if not text:
                    continue
                idx = s.get("sentence_id", len(segments))
                segments.append({
                    "index": int(idx) - 1 if isinstance(idx, (int, float)) else len(segments),
                    "text": text,
                    "start_s": s.get("begin_time", 0) / 1000.0,
                    "end_s": s.get("end_time", 0) / 1000.0,
                })
        if not segments:
            for i, sentence in enumerate(flat_sents):
                text = sentence.get("text", "")
                if not text:
                    continue
                segments.append({
                    "index": i,
                    "text": text,
                    "start_s": sentence.get("begin_time", 0) / 1000.0,
                    "end_s": sentence.get("end_time", 0) / 1000.0,
                })
        return segments

    def _upload_file(self, file_path: str) -> str:
        """Upload local file → OSS URL (SDK or raw HTTP, with retry on 429)."""
        from http import HTTPStatus

        # Strategy A: dashscope SDK (patched SSL)
        try:
            def _sdk_upload():
                from dashscope.files import Files
                result = Files.upload(file_path=file_path, purpose="assistants")
                if result.status_code == HTTPStatus.OK:
                    url = self._extract_url(result.output)
                    if url:
                        print(f"  [ASR] SDK oss_url={url[:80]}...")
                        return url
                    file_id = self._extract_file_id(result.output)
                    if file_id:
                        print(f"  [ASR] SDK file_id={file_id}，通过 GET 获取 url...")
                        url = self._get_oss_by_file_id(file_id)
                        if url:
                            print(f"  [ASR] SDK→oss_url={url[:80]}...")
                            return url
                return None
            url = _retry(_sdk_upload, max_retries=3, base_delay=3.0)
            if url:
                return url
        except Exception as e:
            print(f"  [ASR] SDK upload failed ({e}), raw HTTP fallback")

        # Strategy B: raw HTTP multipart POST (with retry)
        file_name = Path(file_path).name
        boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
        with open(file_path, "rb") as f:
            file_data = f.read()

        body = bytearray()
        def _add(field_name, value, is_file=False):
            body += f"--{boundary}\r\n".encode()
            if is_file:
                body += f'Content-Disposition: form-data; name="{field_name}"; filename="{file_name}"\r\n'.encode()
                body += b"Content-Type: application/octet-stream\r\n\r\n"
                body += value
            else:
                body += f'Content-Disposition: form-data; name="{field_name}"\r\n\r\n'.encode()
                body += f"{value}".encode()
            body += b"\r\n"
        _add("purpose", "assistants")
        _add("file", file_data, is_file=True)
        body += f"--{boundary}--\r\n".encode()

        def _raw_upload():
            req = urllib.request.Request(
                "https://dashscope.aliyuncs.com/api/v1/files",
                data=bytes(body),
                headers={
                    "Content-Type": f"multipart/form-data; boundary={boundary}",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=30, context=_SSL_CTX) as resp:
                return json.loads(resp.read().decode("utf-8"))

        data = _retry(_raw_upload, max_retries=3, base_delay=3.0)

        url = self._extract_url(data)
        if url:
            return url

        # If only file_id returned, GET file detail for oss_url
        file_id = self._extract_file_id(data)
        if file_id:
            print(f"  [ASR] 上传得到 file_id={file_id}，尝试获取 OSS URL...")
            url = self._get_oss_by_file_id(file_id)
            if url:
                print(f"  [ASR] oss_url={url[:80]}...")
                return url
            print(f"  [ASR] GET /files/{file_id} 无 oss_url")

        raise RuntimeError(f"上传失败: {json.dumps(data, ensure_ascii=False)[:300]}")

    def _clean_url(self, raw: str) -> str:
        """Extract URL from raw string (strips backticks, quotes, etc)."""
        if not raw:
            return ""
        import re
        m = re.search(r'https?://[^\s`\'"]+', raw)
        if not m:
            return ""
        url = m.group(0).rstrip("`'\".,;:)!")
        url = re.sub(r'^http://', 'https://', url)
        return url

    def _extract_url(self, data: dict) -> str:
        """Extract oss_url from upload/GET response (handles multiple wrappers)."""
        uploaded = (
            (data.get("output") or {}).get("uploaded_files", [])
            or data.get("uploaded_files", [])
            or (data.get("data") or {}).get("uploaded_files", [])
        )
        if uploaded:
            u = uploaded[0]
            raw = u.get("oss_url") or u.get("url") or u.get("download_url")
            return self._clean_url(raw or "")
        # Direct fields (GET response)
        d = (data.get("data") or data.get("output") or data)
        raw = d.get("oss_url") or d.get("url") or d.get("download_url") or ""
        return self._clean_url(raw)

    def _extract_file_id(self, data: dict) -> str:
        """Extract file_id from upload response."""
        uploaded = (
            (data.get("output") or {}).get("uploaded_files", [])
            or data.get("uploaded_files", [])
            or (data.get("data") or {}).get("uploaded_files", [])
        )
        if uploaded:
            return uploaded[0].get("file_id", "")
        return (data.get("data") or data).get("file_id", "")

    def _get_oss_by_file_id(self, file_id: str) -> str:
        """GET /api/v1/files/{file_id} → oss_url."""
        req = urllib.request.Request(
            f"https://dashscope.aliyuncs.com/api/v1/files/{file_id}",
            headers={"Authorization": f"Bearer {self.api_key}"},
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=15, context=_SSL_CTX) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        url = self._extract_url(data)
        print(f"  [ASR] GET /files/{file_id} → cleaned_url={url[:80]}..." if url else f"  [ASR] GET /files/{file_id} → NO URL (raw: {json.dumps(data, ensure_ascii=False)[:200]})")
        return url

    def release(self) -> None:
        pass
