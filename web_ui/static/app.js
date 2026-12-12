'use strict';
const $ = id => document.getElementById(id);
const all = selector => [...document.querySelectorAll(selector)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({
  '&': '&amp;',
  '<': '&lt;',
  '>': '&gt;',
  '"': '&quot;',
  "'": '&#39;'
} [c]));
const empty = text => '<div class="empty">' + esc(text) + '</div>';
const pct = n => n == null ? '—' : (100 * n).toFixed(1) + '%';
const size = n => (n / 1048576).toFixed(1) + ' MB';
const seconds = n => n == null ? '—' : Math.floor(n / 60) + '分 ' + Math.round(n % 60) + '秒';
const short = path => path.split(/[\\/]/).pop();
const stamp = t => new Date(t * 1000).toLocaleString('zh-CN', {
  hour12: false
});
const grids = ['1x1', '2x2', '3x2', '4x2'];
let token = new URLSearchParams(location.hash.slice(1)).get('token') || new URLSearchParams(location.search).get(
  'token') || sessionStorage.workbenchToken || '';
if (token) sessionStorage.workbenchToken = token;
history.replaceState(null, '', location.pathname);
const url = (path, q = {}) => '/api/' + path + '?' + new URLSearchParams(token ? {
  ...q,
  token
} : q);
const media = (path, download = false) => url('media', download ? {
  path,
  download: 1
} : {
  path
});
let toastTimer;

function toast(message) {
  $('toast').textContent = message;
  $('toast').hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').hidden = true, 5000);
}
window.addEventListener('unhandledrejection', e => toast(e.reason.message));
async function api(path, body, q = {}) {
  const headers = {
    'X-Workbench-Token': token
  };
  const init = {
    headers
  };
  if (body !== undefined) {
    init.method = 'POST';
    headers['Content-Type'] = body instanceof File ? 'application/octet-stream' : 'application/json';
    init.body = body instanceof File ? body : JSON.stringify(body);
  }
  const res = await fetch('/api/' + path + '?' + new URLSearchParams(q), init);
  if (res.status === 401) {
    const value = prompt('请输入工作台访问令牌');
    if (value) {
      sessionStorage.workbenchToken = value;
      location.reload()
    }
    throw Error('需要有效的工作台令牌');
  }
  const data = await res.json();
  if (!res.ok) throw Object.assign(Error(data.error), {code: data.code});
  return data;
}
let tab = 'run',
  state = {},
  config, task = 'run-video',
  uploading = false;
async function show(name) {
  tab = name;
  all('main>section').forEach(el => el.hidden = el.id !== name);
  all('nav button').forEach(b => b.classList.toggle('on', b.dataset.tab === name));
  if (name !== 'review') $('player').pause();
  if (name === 'review') await reviewList(true);
  if (name === 'history') await loadHistory();
  if (name === 'logs') {
    drawLogs();
    await loadSources()
  }
  if (name === 'settings' && !$('env').children.length) checkEnv();
}
all('[data-tab],[data-go]').forEach(b => b.onclick = () => show(b.dataset.tab || b.dataset.go));
const metrics = [
  ['总任务', 'total', '#5146d9', 'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z'],
  ['已通过', 'passed', '#059669', 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M8 12l3 3 5-6'],
  ['待人工复核', 'needs_review', '#d38911', 'M2 12Q12 -3 22 12Q12 27 2 12M15 12a3 3 0 1 1-6 0 3 3 0 0 1 6 0'],
  ['无内容', 'no_content', '#64748b', 'M3 5h18v14H3zM8 12h8'],
  ['失败', 'failed', '#dc4657', 'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M9 9l6 6m0-6-6 6'],
  ['累计 Token', 'tokens', '#3379db', 'M3 17l6-7 5 4 7-9m-6 0h6v6']
];
$('kpi').innerHTML = metrics.map(([title, id, color, d]) => '<div class="metric"><span>' + title +
    '</span><svg width="31" height="31" viewBox="0 0 24 24" fill="none" style="color:' + color +
    '" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="' + d +
    '"/></svg><strong id="m' + id + '">0</strong>' + (id === 'tokens' ? '<small id="eta"></small>' : '') + '</div>')
  .join('');
const reasons = {
  scan_coverage_incomplete: '扫描不完整',
  review_intervals_present: '模型存疑',
  verify_incomplete: '复检不完整',
  residual_after_max_passes: '3 轮残留',
  manual: '人工复核'
};

function renderState(s) {
  if (tab === 'review' && (state.review_count !== s.review_count || (state.running && !s.running))) reviewList(true);
  if (tab === 'history' && state.running && !s.running) loadHistory();
  state = s;
  $('badge').textContent = s.review_count;
  $('connection').textContent = s.stopping ? '停止中' : s.paused ? '已暂停' : s.running ? '运行中' : '空闲';
  $('connection').className = 'lamp ' + (s.running ? 'yes' : '');
  $('lights').innerHTML = ['API Key', 'FFmpeg', 'GPU NVENC', 'ASR'].map(k => {
    const label = k === 'ASR' ? s.asr?.label || 'ASR' : k;
    const hint = k === 'ASR' ? s.asr?.hint : '';
    const light = s.lights[k] == null ? '' : s.lights[k] ? 'yes' : 'no';
    return '<span class="lamp ' + light + '" title="' + esc(hint) + '">' + esc(label) + '</span>';
  }).join('');
  metrics.forEach(([, id]) => $('m' + id).textContent = (s[id] ?? s.counts[id] ?? 0).toLocaleString());
  $('eta').textContent = s.throughput + ' 条/分 · ETA ' + seconds(s.eta_s);
  $('start').disabled = s.running || uploading;
  $('pause').disabled = $('stop').disabled = !s.running || s.stopping;
  $('pause').textContent = s.paused ? '继续派发' : '暂停派发';
  $('progress').textContent = s.total ? s.done + ' / ' + s.total + (s.counts.preview ? ' · 预览 ' + s.counts.preview :
    '') + ' · 等待渲染 ' + s.queued : '';
  $('jobInfo').textContent = s.error || s.batch_id;
  $('jobInfo').className = s.error ? 'danger' : '';
  $('lanes').innerHTML = s.active.map(r => '<tr data-dir="' + esc(r.directory) + '"><td>' + esc(r.video_id) +
      '</td><td>' + esc(r.stage) + '</td><td>' + seconds(r.elapsed_s) + '</td><td>' + pct(r.fraction) + '</td></tr>')
    .join('') || '<tr><td colspan="4" class="empty">' + (s.running ? '等待派发…' : s.total ? '暂无活跃任务，前往历史评测查看结果' :
      '暂无活跃任务，选择素材后开始处理') + '</td></tr>';
  const h = s.hardware;
  $('hardware').innerHTML = [
    ['CPU', h.cpu],
    ['内存', h.memory],
    ['GPU', h.gpu_util_pct],
    ['NVENC', h.gpu_video_enc_pct],
    ['显存', h.gpu_vram_used_mb, ' MB'],
    ['导出盘剩余', h.free_gb, ' GB']
  ].map(([k, v, u]) => '<span class="' + (u === ' GB' && v < 20 ? 'danger' : '') + '">' + k + '<b>' + (v == null ?
    '—' : v + (u || '%')) + '</b></span>').join('');
}
$('lanes').onclick = e => {
  const el = e.target.closest('[data-dir]');
  if (el) {
    $('focus').value = el.cells[0].textContent;
    $('logSource').value = '';
    show('logs')
  }
};
$('grids').innerHTML = grids.map(g => '<label><input type="checkbox" checked value="' + g + '">' + g + '</label>')
  .join('');
let previousMode = 'auto';
all('[data-mode]').forEach(b => b.onclick = () => {
  if (task !== 'eval-grid') previousMode = $('mode').value;
  task = b.dataset.mode;
  all('[data-mode]').forEach(x => x.classList.toggle('on', x === b));
  const evaluation = task === 'eval-grid';
  $('single').hidden = task !== 'run-video';
  $('multi').hidden = task === 'run-video';
  $('gridOptions').hidden = !evaluation;
  ['grid', 'mode', 'fit', 'confirm'].forEach(id => $(id).disabled = evaluation);
  $('mode').value = evaluation ? 'preview' : previousMode;
  $('concurrency').disabled = task !== 'run-batch';
});
$('concurrency').disabled = true;
async function upload(file) {
  if (!file || uploading) return;
  uploading = true;
  $('start').disabled = true;
  $('dropText').textContent = '正在上传 ' + file.name;
  try {
    const res = await api('upload', file, {
      name: file.name
    });
    $('video').value = res.path;
    $('dropText').textContent = file.name + ' · ' + size(file.size);
  } catch (e) {
    $('dropText').textContent = '上传失败，点击重试';
    throw e
  } finally {
    uploading = false;
    $('start').disabled = state.running;
    $('upload').value = ''
  }
}
$('upload').onchange = e => upload(e.target.files[0]);
$('drop').onkeydown = e => {
  if (e.key === 'Enter') $('upload').click()
};
$('drop').ondragover = e => {
  e.preventDefault();
  $('drop').classList.add('drag')
};
$('drop').ondragleave = () => $('drop').classList.remove('drag');
$('drop').ondrop = e => {
  e.preventDefault();
  $('drop').ondragleave();
  upload(e.dataTransfer.files[0])
};
const input = () => ({
  input_dir: $('inputDir').value.trim(),
  keyword: $('keyword').value.trim(),
  skip_existing: $('skip').checked
});
$('scan').onclick = async () => {
  const data = await api('scan-dir', input());
  $('scanTotal').textContent = data.count + ' 条视频 · ' + size(data.size);
  $('files').innerHTML = data.files.map(f => '<div>' + esc(f.name) + ' · ' + size(f.size) + '</div>').join('');
};
$('start').onclick = async () => {
  const params = {
    ...input(),
    video: $('video').value.trim(),
    grid: $('grid').value,
    mode: $('mode').value,
    hwaccel: $('hw').value,
    fit_1080p: $('fit').checked,
    confirm_high_removal: $('confirm').checked,
    concurrency: Number($('concurrency').value),
    gt_dir: $('gt').value.trim(),
    grids: all('#grids input:checked').map(x => x.value)
  };
  if (!params[task === 'run-video' ? 'video' : 'input_dir']) return toast('请先选择素材或填写路径');
  $('runOutputError').hidden = true;
  try {
    renderState(await api('jobs/' + task, params));
  } catch (error) {
    if (error.code !== 'output_unwritable') throw error;
    $('runOutputError').querySelector('span').textContent = '任务未启动。' + error.message;
    $('runOutputError').hidden = false;
    showOutputStatus({ok: false, hint: error.message});
  }
};
['pause', 'stop'].forEach(id => $(id).onclick = async () => renderState(await api('jobs/' + id, {})));

const labels = ['输出目录', 'Base URL', '模型', '最大并发数', '平滑起量速率 (req/s)', '识别后端', '设备', 'VAD 阈值', '电商热词', '运费险同音词',
  '购物入口提示词', '价格尾字映射（字=数字）', 'NVENC 最大槽位', '默认限制为 1080p', '音频边缘淡化 (ms)', '通过后自动清理工作目录'
];
const keys = ['paths.output_root', 'deepseek.base_url', 'deepseek.model', 'deepseek.max_concurrency',
  'deepseek.max_starts_per_sec', 'asr.backend', 'asr.device', 'asr.funasr.speech_noise_thres',
  'asr.funasr.hotwords', 'asr.homophone_hints.insurance_variants', 'asr.homophone_hints.cart_variants',
  'asr.homophone_hints.price_suffix_variants', 'render.nvenc_max_slots', 'render.fit_1080p',
  'render.audio_edge_fade_ms', 'render.cleanup_work_on_pass'
];
let words = {};

function tags(i) {
  const box = $('tag' + i);
  box.innerHTML = words[i].map((w, j) => '<button data-index="' + j + '">' + esc(w) + ' ×</button>').join('');
  box.onclick = e => {
    if (e.target.matches('button')) {
      words[i].splice(Number(e.target.dataset.index), 1);
      tags(i)
    }
  };
}

function setup(data) {
  config = data;
  $('key').placeholder = data.masked_key ? '已配置 ' + data.masked_key : '请输入密钥';
  $('grid').options[0].text = '默认 · 竖 ' + data.grid + ' / 横 ' + data.landscape;
  $('fit').checked = data.values['render.fit_1080p'];
  $('hw').value = data.hwaccel;
  for (const id of ['apiFields', 'renderFields', 'asrFields', 'tags']) $(id).replaceChildren();
  keys.forEach((k, i) => {
    const val = data.values[k];
    if (typeof val === 'object') {
      words[i] = Array.isArray(val) ? val.slice() : Object.entries(val).map(x => x.join('='));
      $('tags').insertAdjacentHTML('beforeend', '<div class="tagbox">' + labels[i] + '<div id="tag' + i +
        '"></div><div class="row"><input placeholder="输入后按回车"><button>添加</button></div></div>');
      tags(i);
      const row = $('tag' + i).nextElementSibling,
        field = row.firstChild;
      row.lastChild.onclick = () => {
        const w = field.value.trim();
        if (!w || words[i].includes(w)) return;
        if (i === 11 && !/^[^=]+=\d+$/.test(w)) return toast('请按“酒=9”格式输入');
        words[i].push(w);
        field.value = '';
        tags(i);
      };
      field.onkeydown = e => {
        if (e.key === 'Enter') row.lastChild.click()
      };
      return;
    }
    const label = document.createElement('label');
    const opts = i === 5 ? ['funasr', 'faster_whisper'] : i === 6 ? ['auto', 'cuda:0', 'cpu'] : null;
    const field = document.createElement(opts ? 'select' : 'input');
    if (opts) opts.forEach(v => field.add(new Option(v, v)));
    else if (typeof val === 'boolean') {
      field.type = 'checkbox';
      field.checked = val
    } else if (typeof val === 'number') field.type = i === 7 ? 'range' : 'number';
    field.id = 'setting' + i;
    if (i === 7) {
      field.min = 0;
      field.max = 1;
      field.step = .01;
      field.oninput = () => label.firstChild.textContent = labels[i] + ' ' + field.value
    }
    field.value = val;
    field.disabled = data.overrides.includes(k);
    label.append(labels[i] + (i === 7 ? ' ' + val : '') + (field.disabled ? ' · 环境变量覆盖' : ''));
    if (typeof val === 'boolean') label.prepend(field);
    else label.append(field);
    if ([0, 1, 7].includes(i)) label.className = 'span';
    $(k.startsWith('deepseek') ? 'apiFields' : k.startsWith('asr') ? 'asrFields' : 'renderFields').append(label);
  });
  $('setting0').oninput = () => {
    $('outputStatus').className = '';
    $('outputStatus').textContent = '保存前可先检查写入权限，缺失的目录会自动创建。';
  };
  $('rules').innerHTML = data.rules.map(t => '<strong>' + esc(t.label) + '</strong><p>' + esc(t.include.join('；')) +
    '</p><p>排除 ' + esc(t.exclude.join('；')) + '</p>').join('') || '未找到 workflow.json';
  const t = data.thresholds;
  if (t.visual_buffer_ms != null) $('rules').innerHTML += '<p>画面缓冲 ' + t.visual_buffer_ms + ' ms · 音频缓冲 ' + t
    .audio_buffer_ms + ' ms · 合并间隔 ' + t.merge_gap_ms + ' ms · 复核阈值 ' + pct(t.review_if_removed_fraction_at_least) +
    '</p>';
}
function showOutputStatus(result) {
  $('outputStatus').className = result.ok ? 'lamp yes' : 'lamp no danger';
  $('outputStatus').textContent = result.hint;
}
$('checkOutput').onclick = async () => {
  const field = $('setting0');
  const path = field.value.trim();
  $('checkOutput').disabled = true;
  try {
    const result = await api('settings/test-output', {output_root: path});
    if (field === $('setting0') && path === field.value.trim()) showOutputStatus(result);
  } finally {
    $('checkOutput').disabled = false;
  }
};
$('saveConfig').onclick = async () => {
  const changes = {};
  keys.forEach((k, i) => {
    const f = $('setting' + i);
    if (f?.disabled) return;
    const v = !f ? (i === 11 ? Object.fromEntries(words[i].map(x => x.split('='))) : words[i]) :
      f.type === 'checkbox' ? f.checked : typeof config.values[k] === 'number' ? Number(f.value) : f.value
      .trim();
    if (JSON.stringify(v) !== JSON.stringify(config.values[k])) changes[k] = v;
  });
  try {
    if (Object.keys(changes).length) setup(await api('settings', changes));
  } catch (error) {
    if (error.code === 'output_unwritable') showOutputStatus({ok: false, hint: error.message});
    throw error;
  }
  if ('asr.backend' in changes && !('paths.output_root' in changes)) checkEnv();
  if ('paths.output_root' in changes) {
    $('runOutputError').hidden = true;
    showOutputStatus({ok: true, hint: '可写 · ' + config.values['paths.output_root']});
    checkEnv();
  }
  toast('配置已保存，新任务生效');
};
$('saveKey').onclick = async () => {
  const result = await api('settings/secrets', {
    DEEPSEEK_API_KEY: $('key').value.trim()
  });
  $('key').value = '';
  $('key').placeholder = '已配置 ' + result.masked_key;
  toast('密钥已保存');
  checkEnv();
};
$('testApi').onclick = async () => {
  $('testApi').disabled = true;
  const output = $('testResult');
  output.textContent = '正在检测文本与视觉接口…';
  try {
    const r = await api('settings/test-api', {});
    const results = Object.entries(r.checks || {});
    output.textContent = (results.length ? r.model : r.detail) + ' · 总耗时 ' + r.rtt_ms + ' ms';
    for (const [key, check] of results) {
      const row = document.createElement('div');
      const label = key === 'text_ok' ? '文本' : '视觉';
      const status = check.ok ? '成功' : '失败';
      row.className = check.ok ? 'success' : 'danger';
      row.textContent = label + (check.attempts > 1 ? '重试后' : '') + status + ' · ' +
        check.elapsed_ms + ' ms' + (check.error ? ' · ' + check.error : '');
      output.append(row);
    }
  } catch (error) {
    output.textContent = '无法完成检测 · ' + error.message;
  } finally {
    $('testApi').disabled = false
  }
};
async function checkEnv() {
  $('env').textContent = '检测中…';
  const checks = await api('env-check');
  if ($('setting0').value === config.values['paths.output_root'] && checks['输出目录写入'])
    showOutputStatus(checks['输出目录写入']);
  $('env').innerHTML = Object.entries(checks).map(([k, v]) => '<div><span class="lamp ' + (v.ok ? 'yes' : 'no') +
    '">' + esc(k) + '</span><small>' + esc(v.hint || '就绪') + '</small></div>').join('');
}
$('check').onclick = checkEnv;

const levels = ['INFO', 'WARN', 'ERROR', 'DEBUG'];
$('levels').insertAdjacentHTML('afterbegin', levels.map(l =>
  '<label><input class="level" type="checkbox" checked value="' + l + '">' + l + '</label>').join(''));
for (const stage of ['probe', 'preprocess', 'asr', 'deepseek_api', 'vision_funnel', 'plan', 'cut_nvenc', 'verify',
    'runner'
  ]) $('stage').add(new Option(stage, stage));
let buffer = [],
  visible = [],
  page = 1,
  request = 0,
  timer, selectedDir = '';
const filter = () => ({
  dir: $('logSource').value,
  level: all('.level:checked').map(el => el.value).join(',') || 'none',
  stage: $('stage').value,
  video_id: $('focus').value.trim(),
  q: $('search').value.trim(),
  retry: $('retry').classList.contains('on') ? '1' : '',
  slow: $('slow').classList.contains('on') ? '1' : ''
});
async function loadSources() {
  const previous = $('logSource').value;
  const data = await api('history');
  $('logSource').length = 1;
  [...data.batches, ...data.reports].forEach(b => $('logSource').add(new Option(short(b.dir), b.dir)));
  $('logSource').value = previous;
}

function line(r, query) {
  const parts = (r.ts.slice(11) + ' ' + r.level + ' ' + r.stage + ' ' + r.msg + (r.elapsed_ms ? ' · ' + r.elapsed_ms +
    'ms' : ''));
  const rx = query ? new RegExp('(' + query.replace(/[.*+?^\x24{}()|[\]\\]/g, '\\$&') + ')', 'ig') : null;
  const html = rx ? parts.split(rx).map((part, i) => i % 2 ? '<mark>' + esc(part) + '</mark>' : esc(part)).join('') :
    esc(parts);
  return '<div class="' + esc(r.level) + '">' + (r.video_id ? '<button data-folder="' + esc(r.directory) + '">' + esc(
    r.video_id) + '</button>' : '') + html + '</div>';
}
async function drawLogs() {
  const seq = ++request,
    f = filter();
  let count;
  if (f.dir) {
    const data = await api('logs/history', undefined, {
      ...f,
      page
    });
    if (seq !== request) return;
    visible = data.rows;
    count = data.total;
  } else {
    visible = buffer.filter(r => f.level.split(',').includes(r.level) && (!f.stage || f.stage === r.stage) && (!f
        .video_id || f.video_id === r.video_id) &&
      (!f.retry || /429|重试|retry/i.test(r.msg)) && (!f.slow || r.elapsed_ms > 10000) && JSON.stringify(r)
      .toLowerCase().includes(f.q.toLowerCase()));
    count = visible.length;
  }
  $('videos').innerHTML = [...new Set([...visible, ...buffer].map(r => r.video_id).filter(Boolean))].map(x =>
    '<option value="' + esc(x) + '"></option>').join('');
  $('logCount').textContent = count + ' 条' + (f.dir ? ' · 第 ' + page + ' 页' : '');
  $('prev').hidden = $('next').hidden = !f.dir;
  $('prev').disabled = page === 1;
  $('next').disabled = page * 500 >= count;
  const terminal = $('terminal'),
    top = terminal.scrollTop;
  terminal.innerHTML = visible.map(r => line(r, f.q)).join('') || empty('暂无符合条件的日志');
  terminal.scrollTop = $('autoScroll').checked ? terminal.scrollHeight : top;
}

function refreshLog() {
  page = 1;
  clearTimeout(timer);
  timer = setTimeout(drawLogs, 130)
}
all('#logs select,#logs input').forEach(el => el.oninput = refreshLog);
['retry', 'slow'].forEach(id => $(id).onclick = () => {
  $(id).classList.toggle('on');
  refreshLog()
});
$('errors').onclick = () => {
  const only = $('errors').classList.toggle('on');
  all('.level').forEach(x => x.checked = !only || ['WARN', 'ERROR'].includes(x.value));
  refreshLog();
};
$('prev').onclick = () => {
  page--;
  drawLogs()
};
$('next').onclick = () => {
  page++;
  drawLogs()
};
$('exportLog').onclick = () => location.href = url('logs/download', {
  ...filter(),
  format: 'log'
});
$('exportAll').onclick = () => location.href = url('logs/download', {
  dir: filter().dir,
  format: 'jsonl'
});

function downloadZip(dir) {
  if (dir) location.href = url('logs/download', {
    format: 'zip',
    dir
  });
  else toast('请先聚焦单条视频或点击日志中的文件名')
}
$('zip').onclick = () => {
  const dirs = [...new Set(visible.map(r => r.directory).filter(Boolean))];
  downloadZip(dirs.length === 1 ? dirs[0] : '');
};
$('downloadZip').onclick = () => downloadZip(selectedDir);
$('close').onclick = () => $('drawer').close();
$('terminal').onclick = e => {
  if (e.target.dataset.folder) openDocs(e.target.dataset.folder)
};
async function openDocs(dir) {
  const data = await api('review/detail', undefined, {
    dir
  });
  selectedDir = dir;
  $('docTitle').textContent = data.run.name;
  $('docTabs').replaceChildren();
  $('doc').textContent = '暂无产物';
  for (const [name, value] of Object.entries(data.documents)) {
    const b = document.createElement('button');
    b.textContent = name;
    b.onclick = () => {
      $('doc').textContent = typeof value === 'string' ? value : JSON.stringify(value, null, 2);
      all('#docTabs button').forEach(el => el.classList.toggle('on', el === b));
    };
    $('docTabs').append(b);
  }
  $('docTabs').firstChild?.click();
  $('drawer').showModal();
}

let queue = [],
  current = null,
  edits = [],
  duration = 0,
  activeIndex = 0;
const player = $('player');
async function reviewList(quiet = false) {
  queue = await api('review/list');
  drawQueue(quiet);
}

function drawQueue(quiet = false) {
  const reason = $('reason').value;
  const rows = queue.filter(r => !reason || r.reason?.includes(reason));
  $('queue').innerHTML = rows.map(r => '<button data-review="' + esc(r.dir) + '">' + esc(r.name) + '<small>' + esc(
      reasons[r.reason] || (r.reason?.startsWith('removed') ? '高删减' : r.reason)) + ' · ' + pct(r.fraction) +
    '</small></button>').join('') || empty('暂无待审核视频');
  if (!rows.length) {
    reviewSeq++;
    current = null;
    player.removeAttribute('src');
    player.load();
    $('reviewControls').hidden = true;
    for (const id of ['evidence', 'decisions', 'timeline']) $(id).replaceChildren();
  } else if (!quiet || !rows.some(r => r.dir === current?.run.dir)) loadReview(rows[0].dir);
  else markSelected();
}

function markSelected() {
  all('[data-review]').forEach(x => x.classList.toggle('on', x.dataset.review === current.run.dir))
}
$('reason').onchange = () => drawQueue();
$('reloadReview').onclick = () => reviewList();
$('queue').onclick = e => {
  const el = e.target.closest('button');
  if (el) loadReview(el.dataset.review)
};
let reviewSeq = 0;
async function loadReview(dir) {
  const seq = ++reviewSeq;
  const data = await api('review/detail', undefined, {
    dir
  });
  if (reviewSeq !== seq) return;
  const plan = data.documents['cut-plan.json'];
  if (!plan) throw Error('裁剪计划缺失');
  current = data;
  duration = plan.source_duration_ms;
  edits = plan.manual_edits || [...plan.delete_intervals.map(x => ({
    ...x,
    decision: 'cut'
  })), ...plan.review_intervals.map(x => ({
    ...x,
    decision: 'review'
  }))];
  activeIndex = 0;
  markSelected();
  $('candidate').disabled = !current.candidate;
  $('reviewControls').hidden = false;
  $('scanGap').hidden = !data.run.rescan;
  document.querySelector('[data-action="confirm_render"]').hidden = data.run.rescan;
  if (data.run.rescan) {
    const coverage = plan.scan_coverage || {};
    const gaps = [];
    if (Object.values(coverage.audio_tracks || {}).includes('incomplete')) gaps.push('音轨分析');
    if (coverage.visual !== 'complete') gaps.push('画面扫描');
    $('gapReason').textContent = (gaps.join('和') || '扫描') + '未完成，补扫后才能渲染。';
    $('rescan').onclick = () => rescan(dir, 1);
  }
  $('reviewReport').onclick = () => openDocs(dir);
  playSource(false);
  buildDecisions();
  timeline();
  evidence();
}

function playSource(candidate, ms) {
  if (!current) return;
  const path = candidate ? current.candidate : current.run.video;
  if (!path) return toast('未找到对应视频');
  const src = candidate ? media(path) : url('media', {
    path,
    review_dir: current.run.dir
  });
  if (player.getAttribute('src') !== src) player.src = src;
  $('candidate').classList.toggle('on', candidate);
  $('original').classList.toggle('on', !candidate);
  if (ms != null) {
    player.currentTime = ms / 1000;
    player.play().catch(() => toast('无法播放，请检查格式和原片路径'))
  }
}
$('original').onclick = () => playSource(false);
$('candidate').onclick = () => playSource(true);

function selectEdit(i) {
  activeIndex = i;
  all('.decision').forEach((el, j) => el.classList.toggle('selected', i === j));
  evidence();
  playSource(false, edits[i].start_ms);
}

function timeline() {
  const points = [...new Set([0, duration, ...edits.flatMap(x => [x.start_ms, x.end_ms])])].filter(t => t >= 0 && t <=
    duration).sort((a, b) => a - b);
  $('timeline').innerHTML = points.slice(0, -1).map((a, j) => {
    const b = points[j + 1],
      i = edits.findIndex(x => x.decision !== 'keep' && x.start_ms <= a && x.end_ms >= b);
    return '<button data-time="' + a + '" data-id="' + i + '" class="' + (edits[i]?.decision || 'keep') +
      '" title="' + a + ' – ' + b + ' ms" style="left:' + pct(a / duration) + ';width:' + ((b - a) * 100 /
        duration) + '%"></button>';
  }).join('');
}
$('timeline').onclick = e => {
  if (e.target.dataset.time == null) return;
  const i = Number(e.target.dataset.id);
  if (i >= 0) {
    activeIndex = i;
    buildDecisions();
    evidence()
  }
  playSource(false, Number(e.target.dataset.time));
};

function evidence() {
  const x = edits[activeIndex] || {
    start_ms: 0,
    end_ms: duration
  };
  const overlap = u => u.start_ms < x.end_ms && u.end_ms > x.start_ms;
  const transcript = current.documents['transcript.json'];
  const text = (transcript?.tracks || []).flatMap(t => t.utterances || []).filter(overlap).map(u => u.text).join(' ');
  const sheets = current.sheets.filter(s => !s.cells || s.cells.some(c => overlap({
    start_ms: c.cover_start_ms,
    end_ms: c.cover_end_ms
  })));
  $('evidence').innerHTML = '<strong>口播原文</strong><p>' + esc(text || '该区间暂无口播记录') + '</p><strong>拼图证据</strong><div>' +
    (sheets.map(s => '<a href="' + esc(media(s.image_path)) +
        '" target="_blank" rel="noreferrer"><img loading="lazy" alt="拼图" src="' + esc(media(s.image_path)) + '"></a>')
      .join('') || '<p>暂无关联拼图</p>') + '</div>';
}

function buildDecisions() {
  $('decisions').innerHTML = edits.map((x, i) => '<div class="decision ' + (i === activeIndex ? 'selected' : '') +
    '"><button class="link">#' + (i + 1) + ' · ' + ({
      cut: '待删',
      review: '存疑',
      keep: '保留'
    })[x.decision] + '</button><p>' + esc(x.reason) +
    '</p><small>开始 / 结束（毫秒）</small><div class="row"><input type="number" min="0" value="' + x.start_ms +
    '"><input type="number" max="' + duration + '" value="' + x.end_ms + '"></div><label><input type="checkbox" ' +
    (x.decision === 'keep' ? 'checked' : '') + '>误报，保留此段</label></div>').join('') || empty('暂无命中区间，请查看复检报告');
  all('.decision').forEach((el, i) => {
    const x = edits[i];
    el.querySelector('button').onclick = () => selectEdit(i);
    el.querySelectorAll('input').forEach((f, j) => f.onchange = () => {
      if (j === 2) {
        if (f.checked) {
          x.previous = x.decision;
          x.decision = 'keep'
        } else x.decision = x.previous || 'cut';
        buildDecisions();
      } else x[j ? 'end_ms' : 'start_ms'] = Number(f.value);
      activeIndex = i;
      timeline();
      evidence();
    });
  });
}
$('addInterval').onclick = () => {
  const start = Math.min(duration - 1, Math.floor(player.currentTime * 1000));
  activeIndex = edits.length;
  edits.push({
    start_ms: start,
    end_ms: Math.min(duration, start + 1000),
    decision: 'cut',
    reason: '人工标记'
  });
  buildDecisions();
  timeline();
  evidence();
  $('decisions').lastChild.scrollIntoView({
    block: 'nearest'
  });
};
all('[data-action]').forEach(b => b.onclick = async () => {
  const action = b.dataset.action;
  if (action === 'reject' && !confirm('标记为废弃并移出待审队列？')) return;
  if (action === 'confirm_render' && !confirm('未勾选保留的待删和存疑区间将被裁剪。复检会调用付费 API，确认渲染并复检？')) return;
  await api('review/action', {
    action,
    dir: current.run.dir,
    intervals: edits
  });
  toast(({
    reject: '已标记废弃',
    save_only: '计划已保存',
    confirm_render: '已加入渲染队列'
  })[action]);
  await reviewList(action === 'save_only');
});


async function rescan(dir, count) {
  if (state.running) return toast('已有任务运行中，请稍后补扫');
  if (!confirm('补扫 ' + count + ' 条视频并自动渲染通过审核的计划？将使用当前配置和可用缓存，缺失的画面、口播分析及成片复检会调用付费 API。新批次保留原记录，不沿用人工修改。')) return;
  renderState(await api('jobs/rescan', {dir, confirm_api_cost: true}));
  await show('run');
}

function batchActions(batch, i) {
  const rescan = batch.rescan_count ? '<button data-rescan="' + i + '">补扫未完成的 ' +
    batch.rescan_count + ' 条</button> ' : '';
  if (!batch.is_batch) return rescan;
  const download = batch.passed ? '<button class="primary" data-export="' + i + '">批量下载成片 ZIP · ' +
    batch.passed + ' 条</button> ' : '<button disabled>暂无复检通过的成片</button> ';
  return download + rescan;
}

function exportCsv(batch) {
  const csv = [
    ['视频', '状态', '删减率', '耗时（秒）', '原因', '文件路径'], ...batch.runs.map(r => [r.name, r.status, pct(r.fraction), r
      .elapsed_s, r.error || r.reason, r.cleaned
    ])
  ];
  const data = csv.map(row => row.map(v => '"' + String(v ?? '').replace(/^[=+\-@\t\r]/, "'$&").replace(/"/g, '""') +
    '"').join(',')).join('\r\n');
  const a = document.createElement('a');
  a.download = short(batch.dir) + '.csv';
  a.href = URL.createObjectURL(new Blob(['\ufeff', data], {
    type: 'text/csv'
  }));
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 5000);
}

function chart(rows) {
  const values = rows.map(r => [r.avg_event_recall, r.avg_event_precision, r.avg_interval_iou, r.llm_stats
    .total_tokens, r.elapsed_s
  ]);
  const colors = ['#5348d9', '#139d85', '#3780d8', '#dfa033', '#8a68c3'];
  return '<svg viewBox="0 0 900 155" width="900" role="img" aria-label="网格各指标对比图">' + ['Recall', 'Precision', 'IoU',
    'Token', '耗时'
  ].map((title, k) => {
    const max = k < 3 ? 1 : Math.max(1, ...values.map(v => v[k]));
    return '<g transform="translate(' + 180 * k + ' 0)"><text x="80" y="16" text-anchor="middle">' + title +
      '</text>' +
      rows.map((r, i) => {
        const h = values[i][k] * 95 / max,
          x = 10 + i * 40;
        return '<rect rx="4" x="' + x + '" y="' + (122 - h) + '" width="27" height="' + h + '" fill="' + colors[
            k] + '"><title>' + values[i][k] + '</title></rect><text x="' + x + '" y="142">' + esc(r.grid) +
          '</text>';
      }).join('') + '</g>';
  }).join('') + '</svg>';
}
async function loadHistory() {
  const data = await api('history');
  $('reports').innerHTML = data.reports.map((report, i) => {
    const rows = Object.values(report.summaries);
    const refs = [...new Set(rows.flatMap(x => x.per_video.map(v => v.ref_type)))];
    return '<details ' + (!i ? 'open' : '') + '><summary>' + stamp(report.time) + ' · ' + esc(short(report
      .dir)) + '</summary><p>参考标注 ' + esc(refs.join(' / ')) + '</p>' + chart(rows) +
      '<table><thead><tr><th>网格</th><th>Recall</th><th>Precision</th><th>IoU</th><th>Token</th><th>耗时</th><th>竖屏默认</th></tr></thead><tbody>' +
      rows.map(r => '<tr><td>' + esc(r.grid) + '</td><td>' + pct(r.avg_event_recall) + '</td><td>' + pct(r
          .avg_event_precision) + '</td><td>' + pct(r.avg_interval_iou) + '</td><td>' + esc(r.llm_stats
          .total_tokens) + '</td><td>' + esc(r.elapsed_s) + ' s</td><td><button data-grid="' + esc(r.grid) +
        '">' + (r.grid === config.grid ? '当前默认' : '设为默认') + '</button></td></tr>').join('') +
      '</tbody></table></details>';
  }).join('') || empty('运行网格对照评测后，可在这里比较召回率、精确率与成本');
  all('[data-grid]').forEach(b => b.onclick = async () => {
    setup(await api('history/apply-grid', {
      grid: b.dataset.grid
    }));
    toast('已设置竖屏默认网格');
    loadHistory();
  });
  $('batches').innerHTML = data.batches.map((batch, i) => '<details><summary>' + stamp(batch.time) + ' · ' + esc(
      short(batch.dir)) + ' <small>' + batch.total + ' 条 · 通过率 ' + pct(batch.passed / (batch.total || 1)) +
    ' · ' + seconds(batch.elapsed_s) + ' · ' + batch.tokens + ' Token</small></summary>' +
    batchActions(batch, i) + '<button data-csv="' + i +
    '">导出 CSV</button> <button data-logs="' + i + '">查看日志</button><table><tbody>' +
    batch.runs.map(r => '<tr><td><button class="link" data-doc="' + esc(r.dir) + '">' + esc(r.name) +
      '</button></td><td>' + esc(r.status) + '</td><td>' + esc(r.error || reasons[r.reason] || r.reason) + '</td><td>' + pct(r
        .fraction) + '</td><td>' + (r.cleaned ? '<a href="' + esc(media(r.cleaned, true)) + '">下载成片</a>' : '') +
      '</td></tr>').join('') + '</tbody></table></details>').join('') || empty('暂无历史批次');
  all('[data-doc]').forEach(b => b.onclick = () => openDocs(b.dataset.doc));
  all('[data-rescan]').forEach(b => b.onclick = () => {
    const batch = data.batches[b.dataset.rescan];
    return rescan(batch.dir, batch.rescan_count);
  });
  all('[data-export]').forEach(b => b.onclick = () => {
    location.href = url('history/export', {dir: data.batches[b.dataset.export].dir});
  });
  all('[data-csv]').forEach(b => b.onclick = () => exportCsv(data.batches[b.dataset.csv]));
  all('[data-logs]').forEach(b => b.onclick = async () => {
    await show('logs');
    $('logSource').value = data.batches[b.dataset.logs].dir;
    refreshLog()
  });
}
$('reloadHistory').onclick = loadHistory;
async function init() {
  setup(await api('settings'));
  const progress = new EventSource(url('stream'));
  progress.onmessage = e => renderState(JSON.parse(e.data));
  progress.onerror = () => $('connection').textContent = '连接中断，重连中';
  const logs = new EventSource(url('logs/stream'));
  let frame;
  logs.onmessage = e => {
    const row = JSON.parse(e.data);
    if (buffer.length && row.seq <= buffer.at(-1).seq) buffer = [];
    buffer.push(row);
    if (buffer.length > 5000) buffer.shift();
    if (tab === 'logs' && !$('logSource').value && !frame) frame = setTimeout(() => {
      frame = null;
      drawLogs()
    }, 90);
  };
}
init();
