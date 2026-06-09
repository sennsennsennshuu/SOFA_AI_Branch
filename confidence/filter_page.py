"""Filter/Confidence panel — NiceGUI page at /filter"""
from pathlib import Path
from nicegui import ui, run
from confidence.bridge import (
    compute_confidence_for_segment,
    delete_low_confidence_segments,
)

# ── 固定阈值 ──
C_FINAL_THRESHOLD = 0.68


def _export_to_delete(opt, results):
    """Export TextGrid + confidence summary for segments below 0.68.

    Creates: opt/name/to_delete/TextGrid/ and opt/name/to_delete/confidence.csv
    """
    import shutil

    low_segs = [s for s in results if s.C_segment < C_FINAL_THRESHOLD]
    if not low_segs:
        return 0, None

    base = Path(opt)
    out_root = base / "to_delete"
    out_tg = out_root / "TextGrid"
    out_tg.mkdir(parents=True, exist_ok=True)

    # Find TextGrid files
    tg_src = base / "TextGrid"
    if not tg_src.exists():
        tg_src = base / "segments" / "TextGrid"

    exported = 0
    for seg in low_segs:
        stem = Path(seg.wav_path).stem
        tg_candidates = list(tg_src.glob(f"{stem}*.TextGrid")) if tg_src.exists() else []
        for tg in tg_candidates:
            shutil.copy2(str(tg), str(out_tg / tg.name))
            exported += 1

    # Evaluated confidence CSV (NOT SOFA raw confidence)
    csv_path = out_root / "confidence.csv"
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("name,confidence\n")
        for seg in sorted(low_segs, key=lambda s: s.C_segment):
            stem = Path(seg.wav_path).stem
            f.write(f"{stem},{seg.C_segment:.4f}\n")

    return exported, out_root


async def auto_confidence(opt, lang, progress_cb=None, log_cb=None):
    """Run confidence evaluation on opt/name directory. Designed for SOFA post-hook.

    Returns list of SegmentConfidence results, stored in ST["_filter_results"].
    """
    opt = Path(opt)
    lab_dir = opt / "segments"
    tg_dir = opt / "TextGrid"
    if not tg_dir.exists():
        tg_dir = opt / "segments" / "TextGrid"

    if not lab_dir.exists():
        return []

    labs = sorted(lab_dir.glob("*.lab"))
    if not labs:
        return []

    results = []
    total = len(labs)
    for i, lab in enumerate(labs):
        # Match TextGrid
        match = None
        for tg in tg_dir.glob(f"{lab.stem}*.TextGrid"):
            match = tg
            break
        if not match:
            for tg in sorted(tg_dir.glob("*.TextGrid")):
                if abs(len(lab.stem) - len(tg.stem)) <= 5:
                    match = tg
                    break

        seg = await run.io_bound(
            compute_confidence_for_segment,
            str(lab), str(match) if match else "", lab.stem,
            lang=lang, singing=True,
        )
        if seg:
            results.append(seg)
            if log_cb:
                log_cb(f"  {lab.stem}: Confidence={seg.C_segment:.3f}")

        if progress_cb:
            progress_cb((i + 1) / total)

    return results


def filter_page(ST):
    """Render the filter page. ST = global STATE dict from webUI."""
    from webUI import _hd, _sb
    _hd()
    _sb()

    output_dir = ST.get("output_dir")
    show_mode = ST.get("filter_view", "chart")

    with ui.column().classes("p-4"):
        ui.label("筛选/置信度评估").classes("text-xl font-bold")

        # ── Auto-detect data dirs ──
        opt = None; info = "请先在 输入输出 界面选择音频文件夹"
        if output_dir and Path(output_dir).exists():
            opt = Path(output_dir)
            seg = opt / "segments"
            tg = opt / "TextGrid"
            if not tg.exists():
                tg = seg / "TextGrid"  # legacy location
            wavs = list(seg.glob("*.wav")) if seg.exists() else []
            labs = list(seg.glob("*.lab")) if seg.exists() else []
            tgs  = list(tg.glob("*.TextGrid")) if tg.exists() else []
            if wavs and labs and tg.exists():
                info = f"opt/{opt.name}/ ({len(wavs)} wav, {len(labs)} lab, {len(tgs)} TextGrid)"
            elif wavs and labs:
                info = f"opt/{opt.name}/ ({len(wavs)} wav, {len(labs)} lab, ⚠ 无 TextGrid)"
            elif wavs:
                info = f"opt/{opt.name}/ ({len(wavs)} wav, ⚠ 无 lab/TextGrid)"

        if not opt or not opt.exists():
            # Scan any opt/* on disk
            for d in sorted(Path("opt").iterdir()) if Path("opt").exists() else []:
                if not d.is_dir(): continue
                seg = d / "segments"
                tg = d / "TextGrid"
                if not tg.exists():
                    tg = seg / "TextGrid"
                wavs = list(seg.glob("*.wav")) if seg.exists() else []
                labs = list(seg.glob("*.lab")) if seg.exists() else []
                if wavs and labs:
                    opt = d
                    tgs = list(tg.glob("*.TextGrid")) if tg.exists() else []
                    info = f"opt/{d.name}/ ({len(wavs)} wav, {len(labs)} lab, {len(tgs)} TextGrid)"
                    break

        if not opt:
            ui.label(info).classes("text-red-500 mt-4")
            return

        name = opt.name
        lang = ST.get("language", "zh")

        ui.label(info).classes("text-sm text-green-500")

        ui.label(f"已处理目录: opt/{name}").classes("text-sm text-gray-500")

        with ui.row().classes("gap-4 mt-2"):
            lang_disp = {"zh":"中文","ja":"日语","en":"英语","zh-yue":"粤语"}.get(lang, lang)
            ui.select([lang_disp], value=lang_disp, label="语言").classes("w-24").disable()
            ui.label(f"C_final 阈值: {C_FINAL_THRESHOLD:.2f}（固定）").classes("text-sm text-gray-400 self-center")

        ui.button("刷新", on_click=lambda: _run_filter(ST))

        ap = ui.linear_progress(0).classes("w-full mt-2")
        al = ui.column().classes("gap-0 mt-2 max-h-48 overflow-y-auto text-sm text-gray-300")

        ui.separator()

        rl = ui.label("点击「刷新」查看结果").classes("text-sm text-gray-400")

        show_mode_ref = [show_mode]  # mutable to allow inline switch without page reload

        def _switch_mode(new_mode):
            show_mode_ref[0] = new_mode
            ST["filter_view"] = new_mode
            results = ST.get("_filter_results", [])
            if results:
                _render_results(results, new_mode, result_box)

        with ui.row().classes("gap-2 mt-2"):
            ui.button("图标模式", on_click=lambda: _switch_mode("chart"))
            ui.button("列表模式", on_click=lambda: _switch_mode("list"))

        result_box = ui.column().classes("mt-2 w-full")

        def _resolve_opt():
            """Re-detect opt directory from current ST state, not stale closure."""
            od = ST.get("output_dir")
            if od and Path(od).exists():
                return Path(od)
            # Fallback: scan opt/* on disk
            for d in sorted(Path("opt").iterdir()) if Path("opt").exists() else []:
                if not d.is_dir(): continue
                if (d / "segments").exists():
                    return d
            return None

        async def _run_filter(ST):
            opt_dir = _resolve_opt()
            if not opt_dir:
                ui.notify("未找到 opt/ 目录，请先在 输入输出 界面选择文件夹", type="warning"); return
            lang_code = ST.get("language", "zh")
            lab_dir = opt_dir / "segments"
            tg_dir = opt_dir / "TextGrid"
            if not tg_dir.exists():
                tg_dir = opt_dir / "segments" / "TextGrid"  # legacy
            if not lab_dir.exists():
                ui.notify("未找到 segments 目录", type="warning"); return

            labs = sorted(lab_dir.glob("*.lab"))
            if not labs: ui.notify("没有 .lab 文件", type="warning"); return

            rl.set_text("正在计算置信度..."); results = []; total = len(labs)
            for i, lab in enumerate(labs):
                match = None
                for tg in tg_dir.glob(f"{lab.stem}*.TextGrid"): match = tg; break
                if not match:
                    for tg in sorted(tg_dir.glob("*.TextGrid")):
                        if abs(len(lab.stem) - len(tg.stem)) <= 5: match = tg; break
                if not match:
                    with al: ui.label(f"  {lab.stem}: 无匹配 TextGrid").classes("text-sm text-yellow-400")
                ap.value = (i + 1) / total
                seg = await run.io_bound(compute_confidence_for_segment,
                    str(lab), str(match) if match else "", lab.stem,
                    lang=lang_code, singing=True)
                if seg:
                    results.append(seg)
                    with al: ui.label(f"  {lab.stem}: Confidence={seg.C_segment:.3f}  ok={sum(1 for p in seg.phonemes if p.flag=='ok')}").classes("text-sm")

            ST["_filter_results"] = results
            rl.set_text(f"筛选完成：{len(results)} 个片段")
            _render_results(results, show_mode_ref[0], result_box)

        if "_filter_results" in ST:
            _render_results(ST["_filter_results"], show_mode_ref[0], result_box)

        ui.separator()
        ui.label("删除低置信度片段").classes("text-lg font-bold mt-2")
        ui.label(f"Confidence < {C_FINAL_THRESHOLD:.2f} 的片段将被删除（含 .wav/.lab/.TextGrid）").classes("text-sm")
        ui.label("此操作不可逆，请确认后执行").classes("text-xs text-gray-400")

        async def _do_delete():
            results = ST.get("_filter_results", [])
            if not results: ui.notify("请先运行筛选", type="warning"); return
            opt_dir = _resolve_opt()
            if not opt_dir: ui.notify("未找到 opt/ 目录", type="warning"); return
            count = sum(1 for s in results if s.C_segment < C_FINAL_THRESHOLD)
            if count == 0: ui.notify("没有需删除的片段", type="info"); return
            async def _confirm():
                deleted = await run.io_bound(delete_low_confidence_segments, str(opt_dir), C_FINAL_THRESHOLD, results)
                ui.notify(f"已删除 {len(deleted)} 个片段", type="positive")
                ST["_filter_results"] = [s for s in results if s.C_segment >= C_FINAL_THRESHOLD]
                _render_results(ST["_filter_results"], show_mode_ref[0], result_box)
            ui.notify(f"确认删除 {count} 个片段？", type="warning", position="top",
                      close_button="确认删除", on_close=_confirm, timeout=0)
        ui.button("删除低置信度片段", on_click=_do_delete).props("color=red").classes("mt-2")

        async def _export_del():
            results = ST.get("_filter_results", [])
            if not results: ui.notify("请先运行筛选", type="warning"); return
            opt_dir = _resolve_opt()
            if not opt_dir: ui.notify("未找到 opt/ 目录", type="warning"); return
            count, out_dir = await run.io_bound(_export_to_delete, opt_dir, results)
            if count == 0:
                ui.notify("没有需导出的片段", type="info")
            else:
                ui.notify(f"已导出 {count} 个 TextGrid → {out_dir}", type="positive")

        with ui.row().classes("gap-2 mt-4"):
            ui.button("导出需删除的 TextGrid", on_click=_export_del).props("outline")


def _render_results(results, mode, box):
    box.clear()
    with box:
        if mode == "chart": _render_chart(results)
        else: _render_list(results)
        total_ok = sum(1 for s in results for p in s.phonemes if p.flag == "ok")
        total_rev = sum(1 for s in results for p in s.phonemes if p.flag == "review")
        total_rej = sum(1 for s in results for p in s.phonemes if p.flag == "reject")
        total = total_ok + total_rev + total_rej or 1
        avg_c = sum(s.C_segment for s in results) / len(results) if results else 0
        ui.label(
            f"总计 {len(results)} 片段, 平均置信度={avg_c:.3f}, "
            f"ok={total_ok}({100*total_ok//total}%) "
            f"review={total_rev}({100*total_rev//total}%) "
            f"reject={total_rej}({100*total_rej//total}%)"
        ).classes("text-sm mt-2")


def _render_chart(results):
    """Vertical confidence histogram: one bar per segment, height = Confidence.
    Bar color: green ≥0.68, yellow <0.68."""
    sorted_results = sorted(results, key=lambda s: s.C_segment, reverse=True)
    avg_conf = sum(s.C_segment for s in results) / len(results) if results else 0

    above = sum(1 for s in results if s.C_segment >= C_FINAL_THRESHOLD)
    ui.label(
        f"共 {len(results)} 个片段  |  平均置信度: {avg_conf:.3f}  |  "
        f"≥{C_FINAL_THRESHOLD:.2f}: {above}/{len(results)} ({100*above//max(len(results),1)}%)"
    ).classes("text-sm font-bold mt-2 mb-2")

    with ui.column().classes("gap-1 w-full"):
        for seg in sorted_results:
            height_pct = max(int(seg.C_segment * 100), 1)
            is_ok = seg.C_segment >= C_FINAL_THRESHOLD
            color = "#4caf50" if is_ok else "#f44336"
            bar_color = "#4caf50" if is_ok else "#ff9800"  # yellow below 0.68
            with ui.row().classes("items-center gap-2 w-full"):
                ui.label(f"{Path(seg.wav_path).stem}").classes("text-xs w-28 truncate")
                with ui.column().classes("items-end"):
                    ui.element("div").style(
                        f"width:{max(height_pct,1)}px;height:14px;background:{bar_color};"
                        f"border-radius:3px;min-width:2px"
                    )
                ui.label(f"{seg.C_segment:.3f}").classes("text-xs").style(f"color:{color};min-width:40px;")


def _render_list(results):
    columns = [
        {"name": "seg", "label": "片段", "field": "seg", "align": "left"},
        {"name": "conf", "label": "Confidence", "field": "conf"},
        {"name": "ok", "label": "ok", "field": "ok"},
        {"name": "review", "label": "review", "field": "review"},
        {"name": "reject", "label": "reject", "field": "reject"},
    ]
    rows = [{"seg": Path(s.wav_path).stem, "conf": f"{s.C_segment:.3f}",
             "ok": sum(1 for p in s.phonemes if p.flag=="ok"),
             "review": sum(1 for p in s.phonemes if p.flag=="review"),
             "reject": sum(1 for p in s.phonemes if p.flag=="reject")}
            for s in sorted(results, key=lambda s: s.C_segment, reverse=True)]
    # Average row
    avg_conf = sum(s.C_segment for s in results) / len(results) if results else 0
    avg_ok = sum(sum(1 for p in s.phonemes if p.flag=="ok") for s in results)
    avg_rv = sum(sum(1 for p in s.phonemes if p.flag=="review") for s in results)
    avg_rj = sum(sum(1 for p in s.phonemes if p.flag=="reject") for s in results)
    rows.insert(0, {"seg": "★ 平均", "conf": f"{avg_conf:.3f}",
                    "ok": avg_ok, "review": avg_rv, "reject": avg_rj})
    ui.table(columns=columns, rows=rows).classes("w-full")
