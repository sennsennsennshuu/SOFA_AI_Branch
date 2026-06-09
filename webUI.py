import asyncio, sys
if sys.platform == 'win32':
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from pathlib import Path
from nicegui import ui, run, app
from pipeline.config import PipelineConfig, ASRConfig, LLMConfig, SOFAConfig
from pipeline.orchestrator import PipelineOrchestrator
import torch

# ── GPU / CUDA detection ──
_GPU_AVAILABLE = torch.cuda.is_available()
_DEV_DEFAULT = "GPU" if _GPU_AVAILABLE else "CPU"
_DEV_STR    = "cuda" if _GPU_AVAILABLE else "cpu"

# ── Auto-shutdown: track active connections ──
_ACTIVE = set()

@app.on_connect
def _on_conn(c):
    _ACTIVE.add(c.id)

@app.on_disconnect
def _on_dis(c):
    _ACTIVE.discard(c.id)
    async def _sd():
        await asyncio.sleep(30)
        if not _ACTIVE:
            _cleanup_on_shutdown()
            app.shutdown()
    asyncio.ensure_future(_sd())

def _cleanup_on_shutdown():
    """Clean up temp/cache files on program exit."""
    import shutil

    # 1. temp/queue_sofa/ — SOFA inference scratch files
    temp_dirs = [
        Path("temp"),
    ]
    for td in temp_dirs:
        if td.exists():
            try:
                shutil.rmtree(str(td), ignore_errors=True)
                print(f"[清理] 已移除 {td}")
            except Exception:
                pass

    # 2. __pycache__ in project (not even/ Lib)
    for pyc in Path(".").rglob("__pycache__"):
        try:
            shutil.rmtree(str(pyc), ignore_errors=True)
        except Exception:
            pass

    # 3. .nicegui/ storage cache
    ng_storage = Path(".nicegui")
    if ng_storage.exists():
        for f in ng_storage.rglob("storage-*.json"):
            try:
                f.unlink(missing_ok=True)
            except Exception:
                pass

ST = {"input_dir":None,"output_dir":None,"language":"zh","api_key":"","api_model":"paraformer-v2","llm_enabled":True,"llm_device":_DEV_STR,"orch":None,"_asr_done":False,"out_format":"TextGrid"}
LL = {"zh":"中文","ja":"日语","en":"英语","zh-yue":"粤语"}
L2C = {v:k for k,v in LL.items()}
MM = {"zh":"Funasr paraformer-zh","ja":"SenseVoice Small","en":"Funasr paraformer-en","zh-yue":"Fun-ASR-MLT-Nano-2512"}

def _sc():
    """Return (labels, label->path dict) for ui.select - 中文优先"""
    labels=[];m={}
    all_files = sorted(Path("sofa_ckpt").glob("**/*.ckpt")) if Path("sofa_ckpt").exists() else []
    # Priority: 中文 → 日语 → 英语 → 粤语
    priority = {"中文":0,"日语":1,"英语":2,"中文-粤语":3}
    entries=[]
    for f in all_files:
        fn=f.name.lower();l=""
        if "japanese" in fn or "jpn" in fn:l="日语"
        elif "mandarin" in fn or "chinese" in fn:l="中文"
        elif "yue" in fn or "cantonese" in fn:l="中文-粤语"
        elif "english" in fn:l="英语"
        label = l if l else f.name
        entries.append((priority.get(label,99),label,f.as_posix()))
    entries.sort(key=lambda x:x[0])
    for _,label,path in entries:
        labels.append(label); m[label]=path
    if not labels:labels=["(none)"];m["(none)"]=""
    return labels,m
def _sd():
    labels=[];m={}
    entries=[]
    for ld in sorted(Path("dictionary").iterdir()) if Path("dictionary").exists() else []:
        if not ld.is_dir():continue
        ln=LL.get(ld.name,ld.name)
        pri = {"中文":0,"日语":1,"英语":2,"粤语":3}.get(ln,99)
        for f in sorted(ld.glob("*.txt")):
            if "ambiguity" in f.name or "usual_words" in f.name or f.name=="japanese-dictionary.txt":continue
            label=f"{ln} ({f.name})"
            entries.append((pri,label,f.as_posix()))
    entries.sort(key=lambda x:x[0])
    for _,label,path in entries:
        labels.append(label); m[label]=path
    if not labels:labels=["(none)"];m["(none)"]=""
    return labels,m

def _hd():
    with ui.header(elevated=True).classes("items-center justify-between"):
        with ui.row().classes("items-center gap-2"):
            ui.label("SOFA_AI_Branch").classes("text-lg font-bold")
def _sb():
    with ui.left_drawer().classes("bg-blue-50") as s:
        s.style("min-width: 180px")
        with ui.column().classes("w-full gap-1 p-2"):
            for k,l in [("input","输入输出"),("asr","ASR"),("sofa","SOFA"),
                        ("filter","筛选"),("lrc","歌词文件转换"),("about","关于")]:
                ui.button(l,on_click=lambda _,kv=k: ui.navigate.to(f"/{kv}")).props("flat").classes("w-full text-left")

@ui.page("/input")
def pg_in():
    _hd();_sb()
    with ui.column().classes("p-4"):
        ui.label("输入输出").classes("text-xl font-bold")
        cur_in = str(ST["input_dir"]) if ST.get("input_dir") else ""
        i=ui.input("输入文件夹路径",value=cur_in,placeholder="例: C:\\Users\\...\\my_songs\\").classes("w-96")
        o=ui.select(["TextGrid","HTK"],value=ST.get("out_format","TextGrid"),label="输出格式",
                    on_change=lambda e:ST.update(out_format=e.value)).classes("w-48")
        # Restore display if input_dir already set
        info_text = "请先选择输入文件夹"
        if ST.get("input_dir") and ST.get("output_dir"):
            fmt = ST.get("out_format","TextGrid")
            parts = ["opt", ST['input_dir'].name]
            parts.append("segments")
            if fmt == "TextGrid": parts.append("TextGrid")
            else: parts.append("htk")
            info_text = "/".join(parts) + "/"
        p=ui.label(info_text).classes("text-sm text-gray-400 whitespace-pre")
        def u():
            if i.value and i.value.strip():
                pp=Path(i.value.strip())
                if pp.exists():
                    ST["input_dir"]=pp;ST["output_dir"]=Path("opt")/pp.name
                    fmt = ST.get("out_format","TextGrid")
                    parts = ["opt", pp.name, "segments"]
                    if fmt == "TextGrid": parts.append("TextGrid")
                    else: parts.append("htk")
                    p.set_text("/".join(parts)+"/")
        i.on("change",u)
        fl=ui.column().classes("gap-0 mt-2")
        def sf():
            d=ST.get("input_dir")
            if not d:return
            w=[p for p in d.glob("**/*") if p.suffix.lower() in(".wav",".flac",".mp3")]
            fl.clear()
            with fl:
                for ww in w:ui.label(f"  {ww.name}").classes("text-sm")
        ui.button("扫描文件",on_click=sf).props("outline")

@ui.page("/asr")
def pg_asr():
    _hd();_sb()

    mode = ST.get("asr_mode","local")
    ST["asr_mode"] = mode
    lang = ST.get("language","zh")

    def _rl(): ui.navigate.to("/asr")

    _run_async = None  # will be set by each mode block
    _sp = [None]       # mutable placeholder for progress bar
    _slc = [None]      # mutable placeholder for log area
    _pg = {"n": 0, "t": 1, "msg": ""}   # shared progress dict

    def _start_progress(pg_dict):
        """Wire a progress dict to the timer (once)."""
        nonlocal _pg
        _pg = pg_dict

    # Single persistent progress timer
    def _poll_progress():
        if _pg["n"] > 0 and _sp[0] and _slc[0]:
            _sp[0].set_value(_pg["n"] / _pg["t"] if _pg["t"] else 0)
            _slc[0].push(_pg["m"])
    ui.timer(0.3, _poll_progress)

    # ── Mode header + switchers ──
    if mode == "local":
        ui.label("ASR (本地)").classes("text-xl font-bold")
        with ui.row().classes("gap-2"):
            ui.button("切换到云端 API", on_click=lambda:(ST.update(asr_mode="cloud"),_rl()))
            ui.button("一步到胃", on_click=lambda:(ST.update(asr_mode="omni"),_rl()))
        ui.select(list(LL.values()), value=LL.get(lang,"中文"), label="语言",
                  on_change=lambda e:(ST.update(language=L2C.get(e.value,"zh")),_rl())).classes("w-48")
        ui.select([MM.get(lang,"Funasr paraformer-zh")], value=MM.get(lang,"Funasr paraformer-zh"), label="模型").classes("w-48")
        ui.checkbox("VAD音频切片开启 (极度推荐)", value=True)
        asr_dev=ui.toggle(["CPU","GPU"],value=_DEV_DEFAULT).style("min-width:120px")
        asr_dev.on("change",lambda e:ST.update(asr_device="cuda" if e.value=="GPU" else "cpu"))
        async def sl():
            if not ST.get("input_dir"):ui.notify("请先选择输入文件夹",type="warning");return
            llm_cfg=LLMConfig(enabled=ST["llm_enabled"],device=ST["llm_device"],api_key=ST.get("llm_api_key"),api_model="qwen3.5-omni-plus")
            ST["orch"]=PipelineOrchestrator(PipelineConfig(input_dir=ST["input_dir"],output_dir=ST["output_dir"],asr=ASRConfig(mode="local",language=ST["language"],vad_enabled=True),llm=llm_cfg))
            _pg={"n":0,"t":1,"msg":""}
            def _cb(n,t,m): _pg["n"]=n;_pg["t"]=t;_pg["m"]=m
            _start_progress(_pg)
            try:r=await run.io_bound(ST["orch"].run_asr,_cb);ST["_asr_done"]=True;ui.notify(f"ASR done: {len(r)} files",type="positive")
            except Exception as e:ui.notify(f"ASR error: {e}",type="negative")
        _run_async = sl
    elif mode == "omni":
        ui.label("ASR (一步到胃)").classes("text-xl font-bold")
        with ui.row().classes("gap-2"):
            ui.button("切换到本地模型", on_click=lambda:(ST.update(asr_mode="local"),_rl()))
            ui.button("切换到云端 API", on_click=lambda:(ST.update(asr_mode="cloud"),_rl()))
        ui.label("服务: 阿里云 qwen3.5-omni-plus").classes("text-sm text-gray-500")
        ui.select(list(LL.values()), value=LL.get(lang,"中文"), label="语言",
                  on_change=lambda e:(ST.update(language=L2C.get(e.value,"zh")),_rl())).classes("w-48")
        ui.input("API Key", password=True, value=ST.get("api_key",""), placeholder="sk-...",
                 on_change=lambda e:ST.update(api_key=e.value)).classes("w-96")
        ui.checkbox("VAD音频切片开启 (极度推荐)", value=True)
        async def _run_omni():
            if not ST.get("input_dir"):ui.notify("请先选择输入文件夹",type="warning");return
            if not ST.get("api_key","").strip():ui.notify("请先填写阿里云 API Key",type="warning");return
            ST["orch"]=PipelineOrchestrator(PipelineConfig(input_dir=ST["input_dir"],output_dir=ST["output_dir"],asr=ASRConfig(mode="omni",language=ST["language"],vad_enabled=True,api_key=ST["api_key"],api_model="qwen3.5-omni-plus"),llm=LLMConfig(enabled=False)))
            _pg={"n":0,"t":1,"msg":""}
            def _cb(n,t,m): _pg["n"]=n;_pg["t"]=t;_pg["m"]=m
            _start_progress(_pg)
            try:r=await run.io_bound(ST["orch"].run_asr,_cb);ST["_asr_done"]=True;ui.notify(f"Omni done: {len(r)} files",type="positive")
            except Exception as e:ui.notify(f"Omni error: {e}",type="negative")
    else:
        ui.label("ASR (云端)").classes("text-xl font-bold")
        with ui.row().classes("gap-2"):
            ui.button("切换到本地模型", on_click=lambda:(ST.update(asr_mode="local"),_rl()))
            ui.button("一步到胃", on_click=lambda:(ST.update(asr_mode="omni"),_rl()))
        ui.label("服务: 阿里云").classes("text-sm text-gray-500")
        ui.select(list(LL.values()), value=LL.get(lang,"中文"), label="语言",
                  on_change=lambda e:(ST.update(language=L2C.get(e.value,"zh")),_rl())).classes("w-48")
        ST["api_model"] = "fun-asr"
        ui.select(["fun-asr"], value="fun-asr", label="模型名称").classes("w-48")
        ui.input("API Key", password=True, value=ST.get("api_key",""), placeholder="sk-...",
                 on_change=lambda e:ST.update(api_key=e.value)).classes("w-96")
        ui.checkbox("VAD音频切片开启 (极度推荐)", value=True)
        async def sc():
            if not ST.get("input_dir"):ui.notify("请先选择输入文件夹",type="warning");return
            if not ST.get("api_key","").strip():ui.notify("请先填写阿里云 API Key",type="warning");return
            llm_cfg=LLMConfig(enabled=ST["llm_enabled"],device=ST["llm_device"],api_key=ST["api_key"],api_model="qwen3.5-omni-plus")
            ST["orch"]=PipelineOrchestrator(PipelineConfig(input_dir=ST["input_dir"],output_dir=ST["output_dir"],asr=ASRConfig(mode="cloud",language=ST["language"],vad_enabled=True,api_key=ST["api_key"],api_model=ST["api_model"]),llm=llm_cfg))
            _pg={"n":0,"t":1,"msg":""}
            def _cb(n,t,m): _pg["n"]=n;_pg["t"]=t;_pg["m"]=m
            _start_progress(_pg)
            try:r=await run.io_bound(ST["orch"].run_asr,_cb);ST["_asr_done"]=True;ui.notify(f"ASR done: {len(r)} files",type="positive")
            except Exception as e:ui.notify(f"ASR error: {e}",type="negative")
        _run_async = sc

    # LLM - omni skips entirely
    if mode != "omni":
        ui.separator()
        ui.label("LLM 消歧纠错").classes("text-lg font-bold")
        import time as _time
        lc=ui.checkbox("启用 LLM 消歧纠错",value=ST.get("llm_enabled",True),
                       on_change=lambda e: (ST.update(llm_enabled=e.value),
                                            ui.navigate.to(f"/asr?llm={int(e.value)}&_={_time.time_ns()}")))
        if ST.get("llm_enabled",True):
            lang_val=ST.get("language","zh")
            d=ui.toggle(["CPU","GPU"],value=_DEV_DEFAULT)
            ST["llm_device"] = "cuda" if _DEV_DEFAULT == "GPU" else "cpu"
            d.on("change",lambda e:ST.update(llm_device="cuda" if e.value=="GPU" else "cpu"))
            if lang_val=="ja":
                ui.label("Qwen3-Swallow" if Path("modules/llm/qwen3-swallow").exists() else "Qwen3-Swallow (not found)").classes("text-sm text-gray-500")
            else:
                ui.label("qwen3.5-omni-plus (云端)").classes("text-sm text-gray-500")
                if ST.get("asr_mode")=="local":
                    ui.input("阿里云 API Key", password=True, value=ST.get("llm_api_key",""), placeholder="sk-...",
                             on_change=lambda e:ST.update(llm_api_key=e.value)).classes("w-96")
                else:
                    ui.label("(复用上方 API Key)").classes("text-xs text-gray-400")

    # ── Progress bar + log (shared by all ASR modes) ──
    _sp[0] = ui.linear_progress(0).classes("w-full mt-2")
    _slc[0] = ui.log().classes("w-full max-h-48 text-sm text-gray-300")

    # ── Start button (at bottom) ──
    if _run_async:
        ui.separator()
        btn_label = "开始 ASR" if mode=="local" else ("端到端生成 lab" if mode=="omni" else "开始 ASR (云端)")
        btn = ui.button(btn_label, on_click=_run_async).props("color=primary").classes("mt-2")
    elif mode == "omni":
        ui.separator()
        ui.button("开始 端到端生成 lab", on_click=_run_omni).props("color=primary").classes("mt-2")

@ui.page("/sofa")
def pg_sofa():
    _hd();_sb()
    with ui.column().classes("p-4"):
        ui.label("SOFA").classes("text-xl font-bold")

        # ── Auto-detect segments dir (mutable for refresh) ──
        seg_dir_ref = [None]               # [0] = current seg_dir Path or None
        seg_label_ref = [None]             # [0] = ui.label for status text

        def _scan_segments():
            sd = None; si = "未检测到 segments 目录"
            if ST.get("output_dir"):
                cand = ST["output_dir"] / "segments"
                wavs = list(cand.glob("*.wav")) if cand.exists() else []
                labs = list(cand.glob("*.lab")) if cand.exists() else []
                if wavs and labs:
                    sd = cand
                    si = f"opt/{ST['output_dir'].name}/segments/ ({len(wavs)} wav, {len(labs)} lab)"
            if not sd:
                for d in sorted(Path("opt").iterdir()) if Path("opt").exists() else []:
                    if not d.is_dir(): continue
                    sg = d / "segments"
                    if sg.exists():
                        wavs = list(sg.glob("*.wav")); labs = list(sg.glob("*.lab"))
                        if wavs and labs:
                            sd = sg; si = f"opt/{d.name}/segments/ ({len(wavs)} wav, {len(labs)} lab)"
                            break
            seg_dir_ref[0] = sd
            if seg_label_ref[0]:
                seg_label_ref[0].set_text(si)
                seg_label_ref[0].classes(replace=f"text-sm {'text-green-500' if sd else 'text-red-500'}")
            return sd, si

        sd, si = _scan_segments()
        seg_label_ref[0] = ui.label(si).classes(f"text-sm {'text-green-500' if sd else 'text-red-500'}")

        async def _refresh_segments():
            _scan_segments()
        ui.button("刷新 segments", on_click=_refresh_segments).props("color=primary").classes("mt-1")

        co_labels,co_map=_sc();sc=ui.select(co_labels,label="SOFA 模型",value=co_labels[0] if co_labels else None).classes("w-96")
        do_labels,do_map=_sd();sd=ui.select(do_labels,label="词典",value=do_labels[0] if do_labels else None).classes("w-96")
        # Model → Dictionary auto-switch
        MODEL_DICT_MAP = {"中文":"zh","日语":"ja","英语":"en","中文-粤语":"zh-yue"}
        def _auto_dict(model_label):
            lang_dir = MODEL_DICT_MAP.get(model_label,"")
            for dl in do_labels:
                if f"({lang_dir}/" in do_map.get(dl,"") or f"\\{lang_dir}\\" in do_map.get(dl,""):
                    sd.value = dl; break
        sc.on("change", lambda e: _auto_dict(e.value))
        sv=ui.toggle(["CPU","GPU"],value=ST.get("sofa_device",_DEV_DEFAULT));ds=ui.label("").classes("text-sm mt-2")
        sv.on("change",lambda e:ST.update(sofa_device=e.value))
        ui.label(f"CUDA: {'可用' if _GPU_AVAILABLE else '不可用 (仅CPU)'}").classes("text-xs text-gray-400")
        async def _run_check():
            sd2, _ = _scan_segments()
            cok=sc.value and sc.value not in("","(none)");dok=sd.value and sd.value not in("","(none)")
            if not cok:ds.set_text("未选择 SOFA 模型")
            elif not dok:ds.set_text("未选择词典")
            elif not sd2:ds.set_text("未检测到 segments/（请先运行 ASR 或手动放入 wav+lab）")
            else:ds.set_text("就绪")
        ui.button("检查依赖",on_click=_run_check).props("outline")
        sp=ui.linear_progress(0).classes("w-full mt-2")
        slog=ui.log().classes("w-full max-h-48 text-sm text-gray-300")
        async def sso():
            sd2, _ = _scan_segments()
            if not sd2:ui.notify("未检测到 segments/ 目录，请先运行 ASR 或手动放入 wav+lab",type="warning");return
            if not sc.value or sc.value in("","(none)"):ui.notify("请选择 SOFA 模型",type="warning");return
            if not sd.value or sd.value in("","(none)"):ui.notify("请选择词典",type="warning");return
            cp=Path(co_map.get(sc.value,""))
            dp=Path(do_map.get(sd.value,""))
            device="cuda" if sv.value=="GPU" else "cpu"
            out_fmt = ST.get("out_format","TextGrid")
            out_fmt_str = "TextGrid" if out_fmt == "TextGrid" else "htk"
            sp.value = 0.01
            slog.clear()
            slog.push("  SOFA 对齐开始...")
            from pipeline.sofa.aligner import SOFAAligner
            aligner = SOFAAligner()
            try:
                # Use streaming subprocess to get real-time progress
                r = await run.io_bound(aligner.align, sd2, cp, dp, device, out_fmt_str)
                import shutil, stat, time

                def _remove_readonly(func, path, exc):
                    """Clear read-only flag and retry delete on Windows."""
                    os.chmod(path, stat.S_IWRITE)
                    func(path)

                def _safe_rmtree(target: Path):
                    if not target.exists():
                        return
                    for _ in range(3):  # retry on lock
                        try:
                            shutil.rmtree(str(target), onerror=_remove_readonly)
                            return
                        except PermissionError:
                            time.sleep(0.5)
                    # Final attempt
                    shutil.rmtree(str(target), ignore_errors=True)

                # Move output dirs from segments/ to opt/name/
                out_root = sd2.parent  # opt/name/
                for dname in ["TextGrid", "htk", "confidence"]:
                    src = sd2 / dname
                    if src.exists():
                        dst = out_root / dname
                        _safe_rmtree(dst)
                        time.sleep(0.1)  # let any file handles release
                        shutil.move(str(src), str(dst))
                sp.value = 1
                slog.push("  SOFA 完成 √")
                ui.notify(f"SOFA done", type="positive")

                # ── 自动运行置信度评估 ──
                slog.push("  正在计算置信度...")
                from confidence.filter_page import auto_confidence
                try:
                    out_root = sd2.parent  # opt/name/
                    results = await auto_confidence(
                        opt=out_root,
                        lang=ST.get("language", "zh"),
                        progress_cb=lambda v: sp.set_value(1.0 + v * 0.5),
                        log_cb=lambda msg: slog.push(msg),
                    )
                    ST["_filter_results"] = results
                    sp.value = 1.5  # beyond 1.0 to indicate confidence phase
                    slog.push(f"  置信度完成 √ {len(results)} 片段")
                    slog.push(f"  平均置信度: {sum(s.C_segment for s in results)/len(results):.3f}" if results else "  无结果")
                    ui.notify(f"置信度完成 ({len(results)} 片段)", type="positive")

                    # ── 覆写 confidence.csv 为评估后置信度 ──
                    conf_dir = out_root / "confidence"
                    conf_dir.mkdir(parents=True, exist_ok=True)
                    csv_path = conf_dir / "confidence.csv"
                    with open(csv_path, "w", encoding="utf-8") as f:
                        f.write("name,confidence\n")
                        for seg in sorted(results, key=lambda s: s.C_segment):
                            stem = Path(seg.wav_path).stem
                            f.write(f"{stem},{seg.C_segment:.4f}\n")
                    slog.push(f"  评估置信度已写入 {csv_path}")
                except Exception as e:
                    slog.push(f"  置信度失败: {e}")
                    ui.notify(f"Confidence error: {e}", type="negative")
            except Exception as e:
                slog.push(f"  SOFA 失败: {e}")
                ui.notify(f"SOFA error: {e}", type="negative")
        ui.button("开始 SOFA",on_click=sso).props("color=primary").classes("mt-4")

@ui.page("/about")
def pg_ab():
    _hd();_sb()
    with ui.column().classes("p-4"):
        ui.label("关于 SOFA_AI_Branch").classes("text-xl font-bold")
        for n,u in [("SOFA","https://github.com/qiuqiao/SOFA"),("SOFA_AI","https://github.com/colstone/SOFA_AI"),("FunASR","https://github.com/modelscope/FunASR"),("Qwen3-Swallow","https://huggingface.co/tokyotech-llm/Qwen3-Swallow-8B-RL-v0.2-AWQ-INT4")]:
            ui.link(n,u,new_tab=True).classes("text-blue-500")
        ui.link("krc2lrc","https://cnblogs.com/dcai",new_tab=True).classes("text-sm text-blue-500 mt-2")
        ui.label("License: MIT License").classes("text-sm text-gray-400 mt-2")

        # Confidence algorithm description
        ui.separator()
        ui.label("置信度算法").classes("text-lg font-bold mt-2")
        with ui.column().classes("text-sm gap-1 mt-1"):
            ui.label("采用 ASR × SOFA 联合五维置信度融合算法：").classes("font-bold")
            ui.label("C_final = 0.25·C_asr + 0.30·C_ctc + 0.20·C_dur + 0.15·C_boundary + 0.10·C_cif")
            for item, desc in [
                ("C_asr", "ASR Token 后验概率（对数平滑 + beta 歌声校正）"),
                ("C_ctc", "CTC 音素后验概率（blank 占比归一化，当前退回到 0.5）"),
                ("C_dur", "音素时长合理性（梯形函数，基于语言学先验）"),
                ("C_boundary", "边界清晰度（CTC 后验对比度，当前退回到 0.5）"),
                ("C_cif", "CIF 权重集中度（归一化香农熵倒数，当前退回到 0.5）"),
            ]:
                ui.label(f"  • {item}：{desc}")
            ui.label("阈值：C_final ≥ 0.68 = ok | 0.65~0.68 = review | < 0.65 = reject")
            ui.label("参考：confidence_framework.py + confidence_algorithm.txt").classes("text-gray-400")

# ── Filter page ──
@ui.page("/filter")
def pg_filter():
    from confidence.filter_page import filter_page
    filter_page(ST)

# ── Lyrics converter ──
@ui.page("/lrc")
def pg_lrc():
    from lrc_converter.lrc_page import lrc_page
    lrc_page(ST)

@ui.page("/")
def pg_root():
    ui.navigate.to("/input")

if __name__ in {"__main__","__mp_main__"}:
    ui.run(title="SOFA_AI_Branch",port=8083,reload=False,show=True)
