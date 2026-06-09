import { chromium } from 'playwright';
import { mkdirSync } from 'fs';
import { join } from 'path';

const OUT_DIR = 'I:\\Chaos_extend_solo\\SOFA_AI-main';
const BASE = 'http://localhost:8083';

const results = [];

function report(test, passed, detail) {
  results.push({ test, passed, detail });
  const status = passed ? 'PASS' : 'FAIL';
  console.log(`[${status}] ${test}: ${detail}`);
}

(async () => {
  const browser = await chromium.launch({ headless: true });
  const ctx = await browser.newContext({ viewport: { width: 1280, height: 900 } });

  // ─── 1. ASR page ───
  console.log('\n=== 1. ASR Page (/asr) ===');
  const page1 = await ctx.newPage();
  await page1.goto(`${BASE}/asr`, { waitUntil: 'networkidle', timeout: 15000 });
  await page1.waitForTimeout(2000);

  // Check local mode is displayed (default)
  const asrLabel = await page1.locator('text=ASR (本地)').first().isVisible().catch(() => false);
  console.log('  ASR (本地) label visible:', asrLabel);

  // Check CPU/GPU toggle exists near VAD checkbox
  const cpuToggle = page1.locator('button:has-text("CPU")');
  const gpuToggle = page1.locator('button:has-text("GPU")');
  const cpuVisible = await cpuToggle.first().isVisible().catch(() => false);
  const gpuVisible = await gpuToggle.first().isVisible().catch(() => false);
  const vadCheckbox = page1.locator('text=VAD音频切片开启').first();
  const vadVisible = await vadCheckbox.isVisible().catch(() => false);
  console.log('  CPU toggle visible:', cpuVisible);
  console.log('  GPU toggle visible:', gpuVisible);
  console.log('  VAD checkbox visible:', vadVisible);
  const hasCpuGpuToggle = cpuVisible && gpuVisible && vadVisible;
  report('ASR: CPU/GPU toggle next to VAD checkbox', hasCpuGpuToggle,
    `CPU=${cpuVisible} GPU=${gpuVisible} VAD=${vadVisible}`);

  // Check that LLM section exists
  const llmLabel = await page1.locator('text=LLM 消歧纠错').first().isVisible().catch(() => false);
  console.log('  LLM section visible:', llmLabel);

  // Check "开始 ASR" button exists and is AFTER LLM section (DOM order check)
  const startBtn = page1.locator('button:has-text("开始 ASR")').first();
  const btnVisible = await startBtn.isVisible().catch(() => false);
  console.log('  开始 ASR button visible:', btnVisible);

  // Check progress bar exists below the button
  const progressBar = page1.locator('.q-linear-progress').first();
  const progressVisible = await progressBar.isVisible().catch(() => false);
  console.log('  Progress bar visible:', progressVisible);

  // Verify button DOM order is after LLM by checking that LLM text appears before button text
  const html = await page1.content();
  const llmPos = html.indexOf('LLM 消歧纠错');
  const btnPos = html.indexOf('开始 ASR');
  const btnAfterLlm = llmPos > 0 && btnPos > llmPos;
  console.log('  LLM position:', llmPos, 'Button position:', btnPos, 'Button after LLM:', btnAfterLlm);
  report('ASR: Button at bottom after LLM + progress bar', btnVisible && btnAfterLlm && progressVisible,
    `Button=${btnVisible} AfterLLM=${btnAfterLlm} Progress=${progressVisible}`);

  // Take screenshot
  await page1.screenshot({ path: join(OUT_DIR, 'asr_bottom.png'), fullPage: true });
  console.log('  Screenshot saved: asr_bottom.png');

  // ─── 2. About page ───
  console.log('\n=== 2. About Page (/about) ===');
  const page2 = await ctx.newPage();
  await page2.goto(`${BASE}/about`, { waitUntil: 'networkidle', timeout: 15000 });
  await page2.waitForTimeout(1500);

  // Check krc2lrc link
  const krcLink = page2.locator('a:has-text("krc2lrc")').first();
  const krcText = await krcLink.isVisible().catch(() => false);
  const krcHref = await krcLink.getAttribute('href').catch(() => null);
  console.log('  krc2lrc link visible:', krcText, 'href:', krcHref);
  const isCorrectLink = krcText && krcHref === 'https://cnblogs.com/dcai';
  report('About: krc2lrc clickable link to cnblogs.com/dcai', isCorrectLink,
    `Visible=${krcText} Href=${krcHref}`);

  await page2.screenshot({ path: join(OUT_DIR, 'about_link.png'), fullPage: true });
  console.log('  Screenshot saved: about_link.png');

  // ─── 3. Lyrics converter page (/lrc) ───
  console.log('\n=== 3. Lyrics Page (/lrc) ===');
  const page3 = await ctx.newPage();
  await page3.goto(`${BASE}/lrc`, { waitUntil: 'networkidle', timeout: 15000 });
  await page3.waitForTimeout(1500);

  // Check preview area has white background
  const preElement = page3.locator('pre').first();
  const bgColor = await preElement.evaluate(el => {
    const style = window.getComputedStyle(el);
    return style.backgroundColor;
  }).catch(() => 'error');
  console.log('  Preview area background-color:', bgColor);

  // Parse RGB color – white should be rgb(255, 255, 255)
  const isWhiteBg = bgColor === 'rgb(255, 255, 255)' || bgColor.includes('255, 255, 255');
  report('LRC: Preview area has WHITE background', isWhiteBg, `Background=${bgColor}`);

  await page3.screenshot({ path: join(OUT_DIR, 'lrc_white.png'), fullPage: true });
  console.log('  Screenshot saved: lrc_white.png');

  // ─── 4. SOFA page ───
  console.log('\n=== 4. SOFA Page (/sofa) ===');
  const page4 = await ctx.newPage();
  await page4.goto(`${BASE}/sofa`, { waitUntil: 'networkidle', timeout: 15000 });
  await page4.waitForTimeout(1500);

  // Find and click "检查依赖" button
  const checkBtn = page4.locator('button:has-text("检查依赖")').first();
  const checkBtnVisible = await checkBtn.isVisible().catch(() => false);
  console.log('  检查依赖 button visible:', checkBtnVisible);

  // Click the button
  if (checkBtnVisible) {
    await checkBtn.click();
    await page4.waitForTimeout(1000);
  }

  // Check for the status text that appears after clicking
  const statusText1 = await page4.locator('text=未选择 SOFA 模型').first().isVisible().catch(() => false);
  const statusText2 = await page4.locator('text=未选择词典').first().isVisible().catch(() => false);
  const statusText3 = await page4.locator('text=请先运行 ASR').first().isVisible().catch(() => false);
  const statusText4 = await page4.locator('text=就绪').first().isVisible().catch(() => false);
  console.log('  Status texts:', { '未选择 SOFA 模型': statusText1, '未选择词典': statusText2, '请先运行 ASR': statusText3, '就绪': statusText4 });

  const statusShown = statusText1 || statusText2 || statusText3 || statusText4;
  report('SOFA: 检查依赖 button updates text on click', statusShown,
    `Shows: ${statusText1 ? '未选择 SOFA 模型' : statusText2 ? '未选择词典' : statusText3 ? '请先运行 ASR' : statusText4 ? '就绪' : 'NO STATUS'}`);

  await page4.screenshot({ path: join(OUT_DIR, 'sofa_check.png'), fullPage: true });
  console.log('  Screenshot saved: sofa_check.png');

  // ─── Summary ───
  console.log('\n========== SUMMARY ==========');
  for (const r of results) {
    const status = r.passed ? 'PASS' : 'FAIL';
    console.log(`[${status}] ${r.test}`);
    console.log(`  Detail: ${r.detail}`);
  }

  const allPassed = results.every(r => r.passed);
  console.log(`\nOverall: ${allPassed ? 'ALL PASSED' : 'SOME FAILED'}`);

  await browser.close();
})();
