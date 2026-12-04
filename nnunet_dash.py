#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.8"
# dependencies = []
# ///
"""
nnU-Net training dashboard: a lean, dependency-free (stdlib curses) TUI.

Read-only. Everything is derived from what is already on disk / in the OS:
  * $nnUNet_results   fold dirs: training_log_*.txt, debug.json, checkpoints, validation/summary.json
  * $nnUNet_raw / $nnUNet_preprocessed   dataset.json, plans, splits
  * /proc             running nnUNetv2_train processes (args, CUDA_VISIBLE_DEVICES, uptime)
  * nvidia-smi        GPU load, and which physical GPU each job is really on
  * train_runs/       train_all.sh scheduler state (queue, status.log, failed, per-try logs)

Usage:  uv run nnunet_dash.py [--results DIR] [--runs DIR] [--interval SEC] [--once]
Keys:   1-4 / Tab  views        ↑↓ jk PgUp/PgDn g/G  move       Enter  details / drill down
        a  active/all jobs      /  filter (Esc clears)          o  training log   e  scheduler log (errors)
        n/p  next/prev job in details                           r  refresh        q  back / quit
"""
from __future__ import annotations

import argparse
import curses
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from statistics import median, pstdev

HERE = Path(__file__).resolve().parent
LOCAL_HOST = socket.gethostname()
DEFAULT_EPOCHS = 1000

# ════════════════════════════ formatting helpers ════════════════════════════


def fmt_dur(s):
    if s is None:
        return '–'
    s = int(max(0, s))
    if s < 60:
        return f'{s}s'
    if s < 3600:
        return f'{s // 60}m'
    if s < 86400:
        return f'{s // 3600}h{s % 3600 // 60:02d}'
    return f'{s // 86400}d{s % 86400 // 3600:02d}h'


def fmt_when(ts, now):
    if ts is None:
        return '–'
    t, n = datetime.fromtimestamp(ts), datetime.fromtimestamp(now)
    if t.date() == n.date():
        return t.strftime('%H:%M')
    if abs(ts - now) < 6 * 86400:
        return t.strftime('%a %H:%M')
    return t.strftime('%m-%d %H:%M')


def fmt_f(x, nd=3):
    if x is None:
        return '–'
    if x != x:
        return 'nan'
    return f'{x:.{nd}f}'


def fmt_gb(mib):
    return f'{mib / 1024:.1f}'


EIGHTHS = ' ▏▎▍▌▋▊▉'


def bar(frac, w):
    frac = 0.0 if frac is None else min(max(frac, 0.0), 1.0)
    cells = frac * w
    full = int(cells)
    rem = int((cells - full) * 8)
    s = '█' * full + (EIGHTHS[rem] if full < w and rem else '')
    return s + '░' * (w - len(s))


SPARK = '▁▂▃▄▅▆▇█'


def spark(vals, w):
    vals = [v for v in vals if v is not None and v == v and abs(v) < 1e30]
    if not vals or w <= 0:
        return ''
    if len(vals) > w:  # average into w buckets
        n, out = len(vals), []
        for i in range(w):
            a = i * n // w
            seg = vals[a:max(a + 1, (i + 1) * n // w)]
            out.append(sum(seg) / len(seg))
        vals = out
    lo, hi = min(vals), max(vals)
    rng = (hi - lo) or 1.0
    return ''.join(SPARK[min(7, int((v - lo) / rng * 7.999))] for v in vals)


def short_trainer(t):
    s = t[len('nnUNetTrainer'):] if t.startswith('nnUNetTrainer') else t
    s = s.lstrip('_')
    return s or t


def short_gpu(name):
    for p in ('NVIDIA ', 'Quadro ', 'GeForce ', 'Tesla '):
        name = name.replace(p, '')
    return name.strip()


def nanmean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else None


# ════════════════════════════ data collection ════════════════════════════

TS_RE = re.compile(r'^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}(?:\.\d+)?): ?(.*)$')
# numbers not glued to identifiers, so 'np.float32(0.6)' / 'array([0.6], dtype=float32)' yield only 0.6
NUM_RE = re.compile(r'(?<![\w.])(?:nan|-?inf|-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)(?![\w.])', re.I)
SPLIT_RE = re.compile(r'(\d+) training and (\d+) validation')


def nums(s):
    return [float(x) for x in NUM_RE.findall(s)]


def parse_ts(s):
    try:
        return datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def parse_log(path):
    """Parse one nnU-Net training_log_*.txt into epoch records + run flags."""
    epochs, info = {}, dict(training_done=False, val_done=False, val_dice=None, n_val=None, n_pred=0,
                            first_ts=None, last_ts=None, lr=None, cur_epoch=None)
    tail = deque(maxlen=14)
    ep = None
    try:
        fh = open(path, errors='replace')
    except OSError:
        return dict(epochs={}, tail=[], **info)
    with fh:
        for raw in fh:
            m = TS_RE.match(raw.rstrip('\n'))
            if not m:
                continue
            msg = m.group(2).strip()
            if not msg:
                continue
            ts = parse_ts(m.group(1))
            info['first_ts'] = info['first_ts'] or ts
            info['last_ts'] = ts
            tail.append((ts, msg))
            if msg.startswith('Epoch ') and msg[6:].strip().isdigit():
                ep = int(msg[6:])
                epochs[ep] = {'start': ts}
                info['cur_epoch'] = ep
            elif ep is not None and msg.startswith('train_loss'):
                v = nums(msg[10:])
                epochs[ep]['tl'] = v[-1] if v else None
            elif ep is not None and msg.startswith('val_loss'):
                v = nums(msg[8:])
                epochs[ep]['vl'] = v[-1] if v else None
            elif ep is not None and msg.startswith('Pseudo dice'):
                epochs[ep]['dice'] = nums(msg[11:])
            elif ep is not None and msg.startswith('Epoch time:'):
                v = nums(msg[11:])
                epochs[ep]['time'] = v[0] if v else None
                epochs[ep]['end'] = ts
            elif ep is not None and msg.startswith('Yayy! New best EMA'):
                v = nums(msg.split(':', 1)[-1])
                epochs[ep]['best'] = v[0] if v else None
            elif msg.startswith('Current learning rate'):
                v = nums(msg.split(':', 1)[-1])
                info['lr'] = v[0] if v else None
            elif msg.startswith('Training done'):
                info['training_done'] = True
            elif msg.startswith('predicting '):
                info['n_pred'] += 1
            elif msg.startswith('Validation complete'):
                info['val_done'] = True
            elif msg.startswith('Mean Validation Dice'):
                v = nums(msg.split(':', 1)[-1])
                info['val_dice'] = v[0] if v else None
            else:
                sm = SPLIT_RE.search(msg)
                if sm:
                    info['n_val'] = int(sm.group(2))
    return dict(epochs=epochs, tail=list(tail), **info)


def log_sort_key(p):
    # training_log_2026_12_4_12_09_16.txt (not zero padded)
    return tuple(int(x) for x in re.findall(r'\d+', p.stem)) or (0,)


class FileCache:
    """Re-parse a file only when its (mtime, size) changed."""

    def __init__(self):
        self.d = {}

    def get(self, path, fn):
        try:
            st = path.stat()
        except OSError:
            return None
        sig = (st.st_mtime, st.st_size)
        hit = self.d.get(path)
        if hit and hit[0] == sig:
            return hit[1]
        val = fn(path)
        self.d[path] = (sig, val)
        return val


def read_json(path):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def parse_debug(path):
    d = read_json(path) or {}
    out = {}
    try:
        out['num_epochs'] = int(d.get('num_epochs'))
    except (TypeError, ValueError):
        pass
    out['gpu_name'] = d.get('gpu_name')
    out['host'] = d.get('hostname')
    out['batch'] = d.get('batch_size')
    m = re.search(r"'patch_size': \[([^\]]*)\]", d.get('configuration_manager', ''))
    out['patch'] = 'x'.join(x.strip() for x in m.group(1).split(',')) if m else None
    out['iters'] = d.get('num_iterations_per_epoch')
    return out


def tail_error(path):
    """Last meaningful error line of a (stderr/stdout) log."""
    try:
        with open(path, 'rb') as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 65536))
            lines = fh.read().decode(errors='replace').splitlines()
    except OSError:
        return None
    pat = re.compile(r'(Error|Exception|Killed|out of memory|Traceback|Segmentation fault|CUDA)')
    for ln in reversed(lines):
        if pat.search(ln) and not ln.lstrip().startswith('File '):
            return ln.strip()[:300]
    return None


class Fold:
    def __init__(self, ds_id, ds_name, config, trainer, plans, fold):
        self.ds_id, self.ds_name, self.config = ds_id, ds_name, config
        self.trainer, self.plans, self.fold = trainer, plans, str(fold)
        self.path = None
        self.epochs = []          # merged epoch records (sorted)
        self.run_epochs = []      # records of the newest log only (for speed estimates)
        self.num_epochs = None
        self.dbg = {}
        self.has_final = self.has_latest = self.has_best = False
        self.latest_mtime = self.best_mtime = self.final_mtime = None
        self.val_dice = None
        self.training_done = self.val_done = False
        self.n_val = None
        self.n_pred = 0
        self.last_write = None
        self.tail = []
        self.log_path = None
        self.lr = None
        self.cur_epoch = self.cur_start = None
        # derived
        self.state = 'empty'
        self.proc = None
        self.gpu_phys = None
        self.gpu_mismatch = False
        self.sched = None
        self.queued = False
        self.sched_error = None
        self.med = None
        self.med_est = False
        self.eta = None
        self.remaining = None
        self.progress = 0.0
        self.best_ema = None
        self.ema = None
        self.last_dice = None

    key = property(lambda s: (s.ds_id, s.config, s.trainer, s.plans, s.fold))
    key4 = property(lambda s: (s.ds_id, s.config, s.trainer, s.fold))
    exp = property(lambda s: (s.ds_id, s.config, s.trainer, s.plans))

    @property
    def done_epochs(self):
        done = [e['ep'] for e in self.epochs if e.get('time') is not None]
        return max(done) + 1 if done else 0

    @property
    def name(self):
        plans = '' if self.plans == 'nnUNetPlans' else f' {self.plans}'
        return f'D{self.ds_id} {self.config} {short_trainer(self.trainer)}{plans} f{self.fold}'

    @property
    def n_total(self):
        return self.num_epochs or DEFAULT_EPOCHS


def load_fold(f, cache):
    p = f.path
    logs = sorted(p.glob('training_log_*.txt'), key=log_sort_key)
    merged = {}
    for lp in logs:
        info = cache.get(lp, parse_log)
        if not info:
            continue
        for ep, rec in info['epochs'].items():
            merged[ep] = dict(rec, ep=ep)  # later (resumed) runs override
        f.training_done |= info['training_done']
        f.val_done |= info['val_done']
        f.val_dice = info['val_dice'] if info['val_dice'] is not None else f.val_dice
        f.n_val = info['n_val'] or f.n_val
    if logs:
        last = cache.get(logs[-1], parse_log)
        f.log_path = logs[-1]
        if last:
            f.tail, f.lr, f.n_pred = last['tail'], last['lr'], last['n_pred']
            f.run_epochs = [dict(r, ep=e) for e, r in sorted(last['epochs'].items())]
            ce = last['cur_epoch']
            if ce is not None and last['epochs'][ce].get('time') is None:
                f.cur_epoch, f.cur_start = ce, last['epochs'][ce].get('start')
        try:
            f.last_write = max(lp.stat().st_mtime for lp in logs)
        except OSError:
            pass
    f.epochs = [merged[e] for e in sorted(merged)]
    f.dbg = cache.get(p / 'debug.json', parse_debug) or {}
    f.num_epochs = f.dbg.get('num_epochs')
    for attr, fn in (('final', 'checkpoint_final.pth'), ('latest', 'checkpoint_latest.pth'), ('best', 'checkpoint_best.pth')):
        try:
            st = (p / fn).stat()
            setattr(f, f'has_{attr}', True)
            setattr(f, f'{attr}_mtime', st.st_mtime)
        except OSError:
            pass
    summ = cache.get(p / 'validation' / 'summary.json', read_json)
    if summ:
        try:
            f.val_dice = float(summ['foreground_mean']['Dice'])
            f.val_done = True
        except (KeyError, TypeError, ValueError):
            pass
    # dice / EMA as nnU-Net computes it (ema = 0.9 ema + 0.1 mean pseudo dice)
    ema = None
    for e in f.epochs:
        d = nanmean(e.get('dice') or [])
        if d is not None:
            ema = d if ema is None else 0.9 * ema + 0.1 * d
            e['ema'] = ema
        if e.get('best') is not None:
            f.best_ema = e['best'] if f.best_ema is None else max(f.best_ema, e['best'])
    f.ema = ema
    if f.epochs:
        f.last_dice = nanmean(f.epochs[-1].get('dice') or []) if f.epochs[-1].get('dice') else None
        if f.last_dice is None:
            for e in reversed(f.epochs):
                if e.get('dice'):
                    f.last_dice = nanmean(e['dice'])
                    break


DS_RE = re.compile(r'^Dataset(\d+)_(.+)$')
EXP_RE = re.compile(r'^(.+?)__(.+)__([^_].*)$')


def ds_id_of(s):
    m = re.search(r'(\d+)', str(s))
    return int(m.group(1)) if m else None


def scan_results(results, cache):
    folds = {}
    if not results or not results.is_dir():
        return folds
    for ds_dir in sorted(results.iterdir()):
        m = DS_RE.match(ds_dir.name)
        if not m or not ds_dir.is_dir():
            continue
        ds_id, ds_name = int(m.group(1)), m.group(2)
        for exp in sorted(ds_dir.iterdir()):
            mm = EXP_RE.match(exp.name)
            if not mm or not exp.is_dir():
                continue
            trainer, plans, config = mm.groups()
            for fd in sorted(exp.glob('fold_*')):
                if not fd.is_dir():
                    continue
                f = Fold(ds_id, ds_name, config, trainer, plans, fd.name[5:])
                f.path = fd
                load_fold(f, cache)
                folds[f.key] = f
    return folds


def scan_datasets(raw, pre, results, cache):
    ds = {}
    for base, kind in ((raw, 'raw'), (pre, 'pre'), (results, 'res')):
        if base and base.is_dir():
            for d in base.iterdir():
                m = DS_RE.match(d.name)
                if m and d.is_dir():
                    e = ds.setdefault(int(m.group(1)), {'id': int(m.group(1)), 'name': m.group(2)})
                    e[kind] = d
    for e in ds.values():
        dj = None
        for kind in ('raw', 'pre'):
            if e.get(kind):
                dj = cache.get(e[kind] / 'dataset.json', read_json)
                if dj:
                    break
        dj = dj or {}
        e['cases'] = dj.get('numTraining')
        ch = dj.get('channel_names') or dj.get('modality') or {}
        e['channels'] = [ch[k] for k in sorted(ch, key=lambda k: int(k) if str(k).isdigit() else 0)]
        labels = dj.get('labels') or {}
        e['labels'] = [k for k, v in labels.items() if v != 0 and k != 'background']
        e['regions'] = any(isinstance(v, (list, tuple)) for v in labels.values())
        e['configs'], e['splits'] = [], None
        if e.get('pre'):
            for pj in sorted(e['pre'].glob('*Plans*.json')):
                plans = cache.get(pj, read_json) or {}
                for c in (plans.get('configurations') or {}):
                    present = (e['pre'] / f'{pj.stem}_{c}').is_dir()
                    if present or 'data_identifier' not in (plans['configurations'][c] or {}):
                        tag = c if pj.stem == 'nnUNetPlans' else f'{pj.stem}:{c}'
                        if present:
                            e['configs'].append(tag)
            sp = cache.get(e['pre'] / 'splits_final.json', read_json)
            e['splits'] = len(sp) if isinstance(sp, list) else None
    return ds


class Proc:
    pass


VALUE_OPTS = {'-tr', '-p', '-pretrained_weights', '-num_gpus', '-device'}


def _boot_time():
    try:
        for ln in open('/proc/stat'):
            if ln.startswith('btime'):
                return int(ln.split()[1])
    except OSError:
        pass
    return 0


BOOT = _boot_time()
HZ = os.sysconf('SC_CLK_TCK') if hasattr(os, 'sysconf') else 100


def scan_procs():
    """Own nnUNetv2_train process trees -> {key: Proc}."""
    uid = os.getuid()
    raw = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            if os.stat(f'/proc/{d}').st_uid != uid:
                continue
            with open(f'/proc/{d}/cmdline', 'rb') as fh:
                argv = [a.decode(errors='replace') for a in fh.read().split(b'\0') if a]
            with open(f'/proc/{d}/stat') as fh:
                st = fh.read()
        except OSError:
            continue
        idx = next((i for i, a in enumerate(argv)
                    if a.endswith('nnUNetv2_train') or a.endswith('run_training.py') or a == 'nnunetv2.run.run_training'), None)
        if idx is None:
            continue
        fields = st[st.rfind(')') + 2:].split()
        raw[int(d)] = (int(fields[1]), argv[idx + 1:], int(fields[19]), argv)
    procs = {}
    for pid, (ppid, args, start, argv) in raw.items():
        if ppid in raw:
            continue  # worker / data-augmentation child
        pos, opts, i = [], {}, 0
        while i < len(args):
            a = args[i]
            if a in VALUE_OPTS and i + 1 < len(args):
                opts[a] = args[i + 1]
                i += 2
                continue
            if a.startswith('-'):
                opts[a] = True
            else:
                pos.append(a)
            i += 1
        if len(pos) < 3:
            continue
        p = Proc()
        p.pid, p.argv = pid, argv
        p.ds_id = ds_id_of(pos[0])
        p.config, p.fold = pos[1], pos[2]
        p.trainer, p.plans = opts.get('-tr', 'nnUNetTrainer'), opts.get('-p', 'nnUNetPlans')
        p.val_only = '--val' in opts
        p.resumed = '--c' in opts
        p.start = BOOT + start / HZ
        p.pids = {pid} | {c for c, v in raw.items() if v[0] == pid}
        p.env = {}
        try:
            with open(f'/proc/{pid}/environ', 'rb') as fh:
                for kv in fh.read().split(b'\0'):
                    k, _, v = kv.decode(errors='replace').partition('=')
                    if k in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER', 'nnUNet_n_proc_DA', 'nnUNet_compile'):
                        p.env[k] = v
        except OSError:
            pass
        p.n_workers = len(p.pids) - 1
        try:
            p.rss = sum(int(open(f'/proc/{q}/statm').read().split()[1]) for q in p.pids) * os.sysconf('SC_PAGE_SIZE')
        except (OSError, ValueError):
            p.rss = None
        procs[(p.ds_id, p.config, p.trainer, p.plans, p.fold)] = p
    return procs


def query_gpus():
    def run(q):
        try:
            r = subprocess.run(['nvidia-smi', f'--query-{q}', '--format=csv,noheader,nounits'],
                               stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, timeout=10)
            return [[x.strip() for x in ln.split(',')] for ln in r.stdout.splitlines() if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            return []

    def num(x):
        try:
            return float(x)
        except ValueError:
            return None

    gpus, by_uuid = [], {}
    for r in run('gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,temperature.gpu'):
        if len(r) < 7:
            continue
        g = dict(idx=int(r[0]), uuid=r[1], name=short_gpu(r[2]), used=num(r[3]), total=num(r[4]),
                 util=num(r[5]), temp=num(r[6]), apps=[])
        gpus.append(g)
        by_uuid[g['uuid']] = g
    apps = {}
    for r in run('compute-apps=pid,gpu_uuid,used_memory'):
        if len(r) >= 3 and r[1] in by_uuid and r[0].isdigit():
            g = by_uuid[r[1]]
            g['apps'].append((int(r[0]), num(r[2])))
            apps.setdefault(int(r[0]), []).append(g['idx'])
    return gpus, apps


EV_RE = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) (START|DONE|FAIL|GIVE UP|SKIP)\s+D(\d+) (\S+) (\S+) fold (\S+)(.*)$')


class Run:
    pass


def scan_runs(runs_dir, cache):
    runs = []
    if not runs_dir or not runs_dir.is_dir():
        return runs
    for rd in sorted(runs_dir.iterdir()):
        sl = rd / 'status.log'
        if not sl.is_file():
            continue
        r = Run()
        r.name, r.path = rd.name, rd
        try:
            r.pid = int((rd / 'pid').read_text().strip())
            r.alive = Path(f'/proc/{r.pid}').exists()
        except (OSError, ValueError):
            r.pid, r.alive = None, False
        try:
            r.lines = sl.read_text(errors='replace').splitlines()
        except OSError:
            r.lines = []
        r.slots = 0
        r.jobs, r.waiting = {}, {}
        r.started = r.finished = None
        for ln in r.lines:
            if ' Run dir: ' in ln:
                r.slots = sum(int(x) for x in re.findall(r'GPU\d+=(\d+)', ln))
                r.started = parse_ts(ln[:19])
            m = re.search(r'WAIT\s+GPU (\d+) has', ln)
            if m:
                r.waiting[m.group(1)] = parse_ts(ln[:19])
            m = re.search(r'GPU (\d+) now has', ln)
            if m:
                r.waiting.pop(m.group(1), None)
            if 'All jobs finished' in ln or 'Finished with failures' in ln or 'Scheduler interrupted' in ln:
                r.finished = parse_ts(ln[:19])
            m = EV_RE.match(ln)
            if not m:
                continue
            ts, ev, ds, cfg, tr, fold, rest = m.groups()
            k = (int(ds), cfg, tr, fold)
            j = r.jobs.setdefault(k, {'tries': 0, 'run': r.name})
            j['ev'], j['ts'] = ev, parse_ts(ts)
            g = re.search(r'on GPU (\d+)', rest)
            if g:
                j['gpu'] = g.group(1)
                r.waiting.pop(g.group(1), None)
            if ev == 'START':
                t = re.search(r'try (\d+)', rest)
                j['tries'] = int(t.group(1)) if t else j['tries'] + 1
                j['logf'] = rd / 'logs' / f'D{ds}_{cfg}_{tr}_fold{fold}_try{j["tries"]}.log'
            if ev == 'FAIL':
                lf = re.search(r'see (\S+)', rest)
                if lf:
                    j['logf'] = HERE / lf.group(1) if not lf.group(1).startswith('/') else Path(lf.group(1))
                j['exit'] = (re.search(r'exit (-?\d+)', rest) or [None, None])[1]
        r.queue = []
        if r.alive:
            try:
                for ln in (rd / 'queue').read_text().splitlines():
                    parts = ln.split()
                    if len(parts) == 4:
                        r.queue.append((int(parts[0]), parts[1], parts[2], parts[3]))
            except OSError:
                pass
        try:
            r.failed = {tuple([int(x.split()[0])] + x.split()[1:]) for x in (rd / 'failed').read_text().splitlines() if x.strip()}
        except OSError:
            r.failed = set()
        if not r.alive:
            r.waiting = {}
        runs.append(r)
    return runs


ORDER = {'stalled': 0, 'failed': 1, 'retrying': 2, 'training': 3, 'validating': 3, 'starting': 3,
         'remote': 4, 'stopped': 5, 'queued': 6, 'done': 7, 'empty': 8}
STATE_STYLE = {
    'training': ('▶', 'run'), 'validating': ('▶', 'run'), 'starting': ('▶', 'run'), 'remote': ('◆', 'run'),
    'stalled': ('!', 'err'), 'failed': ('✗', 'err'), 'retrying': ('↻', 'warn'), 'stopped': ('‖', 'warn'),
    'queued': ('·', 'acc'), 'done': ('✓', 'ok'), 'empty': (' ', 'dim')}
RUNNING = ('training', 'validating', 'starting', 'stalled', 'remote')


class Snapshot:
    pass


def collect(cfg, cache):
    now = time.time()
    s = Snapshot()
    s.now, s.cfg = now, cfg
    s.datasets = scan_datasets(cfg.raw, cfg.pre, cfg.results, cache)
    folds = scan_results(cfg.results, cache)
    procs = scan_procs()
    s.gpus, apps = query_gpus() if cfg.gpu else ([], {})
    s.runs = scan_runs(cfg.runs, cache)
    s.errors = []

    def get_fold(ds_id, config, trainer, plans, fold):
        k = (ds_id, config, trainer, plans, str(fold))
        if k not in folds:
            name = s.datasets.get(ds_id, {}).get('name', '?')
            folds[k] = Fold(ds_id, name, config, trainer, plans, fold)
        return folds[k]

    # processes -> folds, physical GPU
    my_pids = set()
    for p in procs.values():
        f = get_fold(p.ds_id, p.config, p.trainer, p.plans, p.fold)
        f.proc = p
        my_pids |= p.pids
        phys = sorted({g for q in p.pids for g in apps.get(q, [])})
        f.gpu_phys = phys or None
        cvd = p.env.get('CUDA_VISIBLE_DEVICES', '')
        if phys and cvd and re.fullmatch(r'[\d,]+', cvd) and sorted(int(x) for x in cvd.split(',')) != phys:
            f.gpu_mismatch = True
    s.my_pids = my_pids

    # scheduler (latest run wins), matching on (ds, config, trainer, fold)
    by4 = {}
    for f in folds.values():
        by4.setdefault(f.key4, []).append(f)

    def match4(k4):
        cands = by4.get(k4)
        if cands:
            return sorted(cands, key=lambda f: f.plans != 'nnUNetPlans')[0]
        f = get_fold(k4[0], k4[1], k4[2], 'nnUNetPlans', k4[3])
        by4.setdefault(k4, []).append(f)
        return f

    gave_up = set()
    for r in s.runs:
        for k4, j in r.jobs.items():
            f = match4(k4)
            f.sched = j
        gave_up |= r.failed
        for k4 in r.queue:
            match4(k4).queued = True
    s.alive_runs = [r for r in s.runs if r.alive]
    s.run = s.alive_runs[-1] if s.alive_runs else (s.runs[-1] if s.runs else None)

    # per-experiment speed for estimates
    med_exp, med_ds = {}, {}
    for f in folds.values():
        src = f.run_epochs if len([e for e in f.run_epochs if e.get('time')]) >= 2 else f.epochs
        times = [e['time'] for e in src if e.get('time')][-10:]
        if times:
            f.med = median(times)
            med_exp.setdefault(f.exp, []).append(f.med)
            med_ds.setdefault((f.ds_id, f.config), []).append(f.med)

    for f in folds.values():
        if f.med is None:
            est = med_exp.get(f.exp) or med_ds.get((f.ds_id, f.config))
            if est:
                f.med, f.med_est = median(est), True
        n, done = f.n_total, f.done_epochs
        age = now - f.last_write if f.last_write else None
        j = f.sched or {}
        if f.proc:
            if f.proc.val_only or f.training_done or f.has_final:
                f.state = 'validating'
            elif not f.epochs and f.cur_epoch is None:
                f.state = 'starting'
            elif f.cur_epoch == 0 and not done:
                f.state = 'starting'
            else:
                f.state = 'training'
            limit = max(3 * f.med, 1800) if f.med else 3600
            if age is not None and age > limit and f.last_write > f.proc.start - 60:
                f.state = 'stalled'
        elif f.has_final:
            f.state = 'done'
        elif f.queued:
            f.state = 'queued'
        elif (f.dbg.get('host') and f.dbg['host'] != LOCAL_HOST and age is not None
              and age < (max(3 * f.med, 1800) if f.med else 3600)):
            f.state = 'remote'
        elif f.key4 in gave_up or (j.get('ev') == 'GIVE UP'):
            f.state = 'failed'
        elif j.get('ev') == 'FAIL':
            f.state = 'retrying' if any(r.alive and r.name == j.get('run') for r in s.runs) else 'failed'
        elif f.epochs or f.has_latest or f.has_best or f.log_path:
            f.state = 'stopped'
        else:
            f.state = 'empty'

        # progress / ETA
        if f.state in ('training', 'starting', 'stalled', 'remote'):
            in_ep = (now - f.cur_start) if f.cur_start else 0
            partial = min(in_ep / f.med, 0.97) if f.med else 0
            f.progress = (done + partial) / n
            if f.med:
                f.remaining = max(0.0, (n - done) * f.med - min(in_ep, f.med * 0.97))
                f.eta = now + f.remaining
        elif f.state == 'validating':
            f.progress = 1.0
            f.remaining = 0
        elif f.state == 'done':
            f.progress = 1.0
        else:
            f.progress = done / n
            if f.med:
                f.remaining = (n - done) * f.med
        if j.get('logf') and f.state in ('failed', 'retrying', 'stopped', 'stalled'):
            f.sched_error = cache.get(j['logf'], tail_error)

    s.folds = sorted(folds.values(), key=lambda f: (ORDER.get(f.state, 9), f.ds_id, f.config, f.trainer, f.plans,
                                                    int(f.fold) if f.fold.isdigit() else 99))
    s.counts = {}
    for f in s.folds:
        s.counts[f.state] = s.counts.get(f.state, 0) + 1

    # experiments
    s.exps = {}
    for f in s.folds:
        s.exps.setdefault(f.exp, []).append(f)

    # queue drain estimate (work / slots)
    s.drain = None
    if s.alive_runs:
        work, unknown = 0.0, 0
        for f in s.folds:
            if f.state in ('training', 'starting', 'stalled', 'queued', 'retrying'):
                if f.remaining is not None:
                    work += f.remaining
                else:
                    unknown += 1
        slots = sum(r.slots for r in s.alive_runs) or max(1, sum(1 for f in s.folds if f.proc))
        s.drain = (work / max(1, slots), unknown)

    # host info
    try:
        du = shutil.disk_usage(str(cfg.results))
        s.disk = (du.free, du.total)
    except OSError:
        s.disk = None
    try:
        s.load = os.getloadavg()[0]
    except OSError:
        s.load = None
    s.mem_avail = None
    try:
        for ln in open('/proc/meminfo'):
            if ln.startswith('MemAvailable'):
                s.mem_avail = int(ln.split()[1]) * 1024
    except OSError:
        pass
    s.ncpu = os.cpu_count()
    s.alerts = build_alerts(s)
    return s


def build_alerts(s):
    A = []
    mism = [f for f in s.folds if f.gpu_mismatch]
    if mism:
        ex = mism[0]
        A.append(('err', f'{len(mism)} job(s) run on a different GPU than CUDA_VISIBLE_DEVICES says '
                         f'(e.g. {ex.name}: CVD={ex.proc.env.get("CUDA_VISIBLE_DEVICES")} → nvidia-smi GPU '
                         f'{",".join(map(str, ex.gpu_phys))}). Export CUDA_DEVICE_ORDER=PCI_BUS_ID.', ex))
    for f in s.folds:
        if f.state == 'stalled':
            A.append(('err', f'{f.name}: no log output for {fmt_dur(s.now - f.last_write)} (process alive, pid {f.proc.pid})', f))
        elif f.state == 'failed':
            A.append(('err', f'{f.name}: failed{" after %d tries" % f.sched["tries"] if f.sched else ""}'
                             f'{" — " + f.sched_error if f.sched_error else ""}', f))
        elif f.state == 'retrying':
            A.append(('warn', f'{f.name}: crashed, scheduler will retry{" — " + f.sched_error if f.sched_error else ""}', f))
        if f.state in RUNNING and f.epochs:
            e = f.epochs[-1]
            bad = [k for k in ('tl', 'vl') if e.get(k) is not None and e[k] != e[k]]
            if bad or (e.get('dice') and all(d != d for d in e['dice'])):
                A.append(('err', f'{f.name}: NaN in epoch {e["ep"]} ({", ".join(bad) or "dice"})', f))
    stopped = [f for f in s.folds if f.state == 'stopped']
    if stopped:
        A.append(('warn', f'{len(stopped)} fold(s) interrupted and not queued: '
                          + ', '.join(f.name for f in stopped[:4]) + (' …' if len(stopped) > 4 else '')
                          + '  (resume with nnUNetv2_train … --c)', stopped[0]))
    noval = [f for f in s.folds if f.state == 'done' and not f.val_done]
    if noval:
        A.append(('warn', f'{len(noval)} finished fold(s) without validation/summary.json: '
                          + ', '.join(f.name for f in noval[:4]) + '  (run with --val)', noval[0]))
    for r in s.runs[-1:]:
        if not r.alive and r.queue == [] and not r.finished:
            try:
                left = len([x for x in (r.path / 'queue').read_text().splitlines() if x.strip()])
            except OSError:
                left = 0
            if left:
                A.append(('warn', f'scheduler {r.name} is not running but {left} job(s) remain in its queue', None))
    if s.run and s.run.alive and s.run.waiting:
        A.append(('info', 'scheduler waiting for free VRAM on GPU ' + ', '.join(sorted(s.run.waiting)), None))
    if s.disk and (s.disk[0] < 50e9 or s.disk[0] / s.disk[1] < 0.05):
        A.append(('err', f'low disk space on nnUNet_results: {s.disk[0] / 1e9:.0f} GB free', None))
    if s.mem_avail is not None and s.mem_avail < 16e9:
        A.append(('warn', f'low host memory: {s.mem_avail / 1e9:.0f} GB available', None))
    return A


# ════════════════════════════ views (backend-agnostic lines) ════════════════════════════


class Line:
    __slots__ = ('segs', 'item')

    def __init__(self, *segs, item=None):
        self.segs = [x if isinstance(x, tuple) else (str(x), '') for x in segs]
        self.item = item

    def text(self):
        return ''.join(t for t, _ in self.segs)


def table(cols, rows, width):
    """cols: (key, title, width, align, priority); rows: (cells{key: (text, style)}, item).
    Drops low-priority columns until the table fits."""
    cols = list(cols)
    while sum(c[2] + 1 for c in cols) > width and len(cols) > 1:
        cols.remove(min(cols, key=lambda c: c[4]))
    hdr = Line(*[(fit(c[1], c[2], c[3]) + ' ', 'head') for c in cols])
    out = [hdr]
    for cells, item in rows:
        segs = []
        for c in cols:
            t, st = cells.get(c[0], ('', ''))
            segs.append((fit(t, c[2], c[3]) + ' ', st))
        out.append(Line(*segs, item=item))
    return out


def fit(t, w, align='<'):
    t = str(t)
    if len(t) > w:
        return t[:max(0, w - 1)] + '…' if w > 1 else t[:w]
    return t.rjust(w) if align == '>' else t.ljust(w)


def ds_label(f):
    return f'{f.ds_id} {f.ds_name}'


def gpu_cell(f, s):
    if f.gpu_phys:
        g = next((g for g in s.gpus if g['idx'] == f.gpu_phys[0]), None)
        t = ','.join(map(str, f.gpu_phys)) + (f' {g["name"]}' if g else '')
        return (('!' if f.gpu_mismatch else '') + t, 'err' if f.gpu_mismatch else '')
    if f.proc and f.proc.env.get('CUDA_VISIBLE_DEVICES'):
        # without PCI_BUS_ID ordering the CVD number need not be the nvidia-smi index
        pci = f.proc.env.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
        return ('cvd ' + f.proc.env['CUDA_VISIBLE_DEVICES'] + ('' if pci else '?'), 'dim' if pci else 'warn')
    if f.state == 'remote':
        return (f.dbg.get('host') or '?', 'dim')
    return ('', '')


def state_cell(f):
    g, st = STATE_STYLE.get(f.state, ('?', ''))
    label = {'training': 'train', 'validating': 'val', 'starting': 'init'}.get(f.state, f.state)
    return (f'{g} {label}', st)


def job_row(f, s):
    now = s.now
    n, done = f.n_total, f.done_epochs
    st = STATE_STYLE.get(f.state, ('', ''))[1]
    c = {'st': state_cell(f), 'ds': (ds_label(f), ''), 'cfg': (f.config, 'dim'),
         'tr': (short_trainer(f.trainer) + ('' if f.plans == 'nnUNetPlans' else f' [{f.plans}]'), 'bold'),
         'f': (f.fold, ''), 'gpu': gpu_cell(f, s)}
    if f.state == 'validating':
        pv = f'{f.n_pred}/{f.n_val}' if f.n_val else str(f.n_pred)
        c['prog'] = (bar(f.n_pred / f.n_val if f.n_val else 0, 10) + ' val', 'run')
        c['ep'] = (pv, 'run')
    elif f.state in ('empty', 'queued') and not done:
        c['prog'] = (bar(0, 10), 'dim')
        c['ep'] = (f'0/{n}', 'dim')
    else:
        c['prog'] = (bar(f.progress, 10) + f' {f.progress * 100:3.0f}%', st if f.state != 'done' else 'ok')
        c['ep'] = (f'{done}/{n}', '')
    if f.med:
        c['spe'] = (('~' if f.med_est else '') + f'{f.med:.0f}', 'dim' if f.med_est else '')
    if f.state in ('training', 'starting', 'stalled', 'remote') and f.remaining is not None:
        c['eta'] = (('~' if f.med_est else '') + fmt_dur(f.remaining), 'bold')
        c['fin'] = (fmt_when(f.eta, now), '')
    elif f.state == 'done':
        c['eta'] = ('✓', 'ok')
        c['fin'] = (fmt_when(f.final_mtime, now), 'dim')
    elif f.remaining is not None:
        c['eta'] = ('(' + fmt_dur(f.remaining) + ')', 'dim')
    c['ema'] = (fmt_f(f.best_ema), '')
    if f.val_dice is not None:
        c['dice'] = (fmt_f(f.val_dice), 'ok')
    elif f.last_dice is not None:
        c['dice'] = (fmt_f(f.last_dice), 'dim')
    if f.last_write and f.state not in ('done', 'queued', 'empty'):
        age = now - f.last_write
        warn = f.med and age > 1.5 * f.med + 120
        c['upd'] = (fmt_dur(age), 'warn' if warn else 'dim')
    return c


JOB_COLS = [('st', 'State', 9, '<', 100), ('ds', 'Dataset', 15, '<', 95), ('cfg', 'Config', 10, '<', 60),
            ('tr', 'Trainer', 20, '<', 99), ('f', 'F', 3, '<', 98), ('gpu', 'GPU', 11, '<', 70),
            ('prog', 'Progress', 15, '<', 90), ('ep', 'Epoch', 9, '>', 80), ('spe', 's/ep', 5, '>', 40),
            ('eta', 'ETA', 7, '>', 88), ('fin', 'Done at', 11, '>', 50), ('ema', 'EMA★', 5, '>', 75),
            ('dice', 'Dice', 5, '>', 72), ('upd', 'Log', 5, '>', 45)]


def matches(f, ui):
    if ui.exp_filter and f.exp != ui.exp_filter:
        return False
    if ui.ds_filter is not None and f.ds_id != ui.ds_filter:
        return False
    if ui.filter:
        hay = f'd{f.ds_id} {f.ds_id} {f.ds_name} {f.config} {f.trainer} {f.plans} f{f.fold} fold{f.fold} {f.state}'.lower()
        return all(tok in hay for tok in ui.filter.lower().split())
    return True


def view_jobs(s, ui, width):
    L = []
    # GPUs
    if s.gpus:
        L.append(Line(('GPUs', 'head'), (f'  (nnUNet_n_proc_DA per job: {next((f.proc.env.get("nnUNet_n_proc_DA") for f in s.folds if f.proc and f.proc.env.get("nnUNet_n_proc_DA")), "default")})', 'dim')))
        for g in s.gpus:
            mine = [f for f in s.folds if f.gpu_phys and g['idx'] in f.gpu_phys]
            mine_pids = {p for f in mine for p in f.proc.pids}
            others = [a for a in g['apps'] if a[0] not in mine_pids]
            mem = (g['used'] or 0) / (g['total'] or 1)
            segs = [(f'{g["idx"]:>2} ', 'bold'), (fit(g['name'], 9) + ' ', ''),
                    (bar(mem, 8), 'warn' if mem > 0.92 else ('run' if mine else 'dim')),
                    (f' {fmt_gb(g["used"] or 0):>4}/{fmt_gb(g["total"] or 0):<4}G ', ''),
                    (f'{g["util"] or 0:3.0f}% ', 'ok' if (g['util'] or 0) >= 50 else 'dim'),
                    (f'{g["temp"] or 0:3.0f}°C ', 'warn' if (g['temp'] or 0) >= 85 else 'dim')]
            if mine:
                segs.append(('│ ', 'dim'))
                segs.append((' · '.join(f'{f.name}' for f in mine), 'run'))
            if others:
                segs.append((f'  +{len(others)} foreign proc ({fmt_gb(sum(a[1] or 0 for a in others))}G)', 'dim'))
            if not mine and not others and (g['util'] or 0) < 5:
                segs.append(('│ idle', 'ok'))
            L.append(Line(*segs))
        L.append(Line(''))
    # jobs
    if ui.show_all:
        jobs = [f for f in s.folds if matches(f, ui)]
    else:
        jobs = [f for f in s.folds if f.state not in ('done', 'empty') and matches(f, ui)]
    hidden = len([f for f in s.folds if matches(f, ui)]) - len(jobs)
    title = 'All folds' if ui.show_all else 'Active jobs'
    L.append(Line((title, 'head'), (f'  {len(jobs)} shown' + (f', {hidden} done/empty hidden (a: show all)' if hidden else ''), 'dim')))
    if jobs:
        L += table(JOB_COLS, [(job_row(f, s), f) for f in jobs], width)
    else:
        L.append(Line(('  nothing here', 'dim')))
    # alerts
    if s.alerts:
        L.append(Line(''))
        L.append(Line(('Alerts', 'head')))
        for lvl, msg, f in s.alerts:
            g = {'err': '✗', 'warn': '!', 'info': 'i'}[lvl]
            L.append(Line((f' {g} ', lvl if lvl != 'info' else 'acc'), (msg, ''), item=f))
    return L


def fold_cell(f):
    if f is None:
        return ('   –  ', 'dim')
    g, st = STATE_STYLE.get(f.state, ('?', ''))
    if f.state == 'done':
        return (f'{g} {fmt_f(f.val_dice)[1:] if f.val_dice is not None and f.val_dice < 1 else " done"}', 'ok')
    if f.state == 'validating':
        return (f'{g}  val', st)
    if f.state in ('queued', 'empty') and not f.done_epochs:
        return (f'{g}   q' if f.state == 'queued' else '   –', st)
    if f.state == 'failed':
        return (f'{g} fail', st)
    return (f'{g} {f.progress * 100:3.0f}%', st)


def view_matrix(s, ui, width):
    L = []
    by_ds = {}
    for k, fl in s.exps.items():
        if ui.ds_filter is not None and k[0] != ui.ds_filter:
            continue
        if ui.filter and not any(matches(f, ui) for f in fl):
            continue
        by_ds.setdefault(k[0], []).append(k)
    if not by_ds:
        L.append(Line(('no experiments in nnUNet_results', 'dim')))
    for ds_id in sorted(by_ds):
        d = s.datasets.get(ds_id, {})
        info = [f'{d.get("cases") or "?"} cases'] if d else []
        if d.get('channels'):
            info.append('+'.join(d['channels']))
        if d.get('labels'):
            info.append('→ ' + ', '.join(d['labels'][:6]) + (' …' if len(d['labels']) > 6 else ''))
        L.append(Line((f'Dataset{ds_id:03d}_{d.get("name", "?")}', 'head'), ('  ' + ' · '.join(info), 'dim')))
        exps = sorted(by_ds[ds_id], key=lambda k: (k[1], k[3], k[2]))
        folds_all = sorted({f.fold for k in exps for f in s.exps[k]} | {'0', '1', '2', '3', '4'},
                           key=lambda x: (not x.isdigit(), int(x) if x.isdigit() else 0, x))
        cols = [('tr', 'Trainer', 22, '<', 100), ('cfg', 'Config', 10, '<', 60)]
        cols += [(f'f{x}', f'  f{x}', 6, '<', 90) for x in folds_all]
        cols += [('n', 'Done', 4, '>', 85), ('cv', 'CV Dice', 13, '<', 95), ('ema', 'EMA★', 5, '>', 70),
                 ('prog', 'Progress', 14, '<', 50), ('eta', 'ETA', 7, '>', 80)]
        rows = []
        for k in exps:
            fl = {f.fold: f for f in s.exps[k]}
            c = {'tr': (short_trainer(k[2]) + ('' if k[3] == 'nnUNetPlans' else f' [{k[3]}]'), 'bold'), 'cfg': (k[1], 'dim')}
            for x in folds_all:
                c[f'f{x}'] = fold_cell(fl.get(x))
            nfold = len([x for x in folds_all if x.isdigit()])
            done = [f for f in fl.values() if f.state == 'done']
            c['n'] = (f'{len(done)}/{nfold}', 'ok' if len(done) >= nfold else '')
            vd = [f.val_dice for f in done if f.val_dice is not None]
            if vd:
                c['cv'] = (f'{sum(vd) / len(vd):.4f}' + (f'±{pstdev(vd):.3f}' if len(vd) > 1 else ''), 'ok')
            ema = [f.best_ema for f in fl.values() if f.best_ema is not None and f.state != 'done']
            if ema:
                c['ema'] = (fmt_f(sum(ema) / len(ema)), '')
            tot = sum(f.n_total for f in fl.values()) + max(0, nfold - len([x for x in fl if x.isdigit()])) * DEFAULT_EPOCHS
            prog = sum(f.progress * f.n_total for f in fl.values()) / tot if tot else 0
            c['prog'] = (bar(prog, 8) + f' {prog * 100:3.0f}%', 'ok' if prog >= 1 else 'run')
            rem = [f.remaining for f in fl.values() if f.state in RUNNING and f.remaining is not None]
            if rem:
                c['eta'] = (fmt_dur(max(rem)), 'bold')
            rows.append((c, k))
        L += table(cols, rows, width)
        L.append(Line(''))
    L.append(Line(('✓ done (final val Dice)  ▶ running  ‖ interrupted  · queued  ✗ failed  ↻ retrying  ! stalled  ◆ other host', 'dim')))
    L.append(Line(('CV Dice = mean±sd of final validation Dice over finished folds · EMA★ = mean best EMA pseudo Dice of unfinished folds', 'dim')))
    return L


def view_datasets(s, ui, width):
    cols = [('id', 'ID', 4, '>', 100), ('name', 'Name', 18, '<', 99), ('cases', 'Cases', 5, '>', 90),
            ('ch', 'Channels', 16, '<', 70), ('lab', 'Labels', 18, '<', 65), ('stage', 'raw/pre/res', 11, '<', 80),
            ('cfg', 'Preprocessed configs', 24, '<', 60), ('sp', 'Splits', 6, '>', 50),
            ('exp', 'Exps', 4, '>', 85), ('folds', 'Folds ✓/▶/Σ', 11, '>', 88), ('best', 'Best CV Dice', 26, '<', 75)]
    rows = []
    for ds_id in sorted(s.datasets):
        d = s.datasets[ds_id]
        fl = [f for f in s.folds if f.ds_id == ds_id]
        exps = {f.exp for f in fl}
        best = None
        for k in exps:
            vd = [f.val_dice for f in s.exps[k] if f.state == 'done' and f.val_dice is not None]
            if vd and (best is None or sum(vd) / len(vd) > best[0]):
                best = (sum(vd) / len(vd), len(vd), k)
        c = {'id': (str(ds_id), 'bold'), 'name': (d['name'], 'bold'), 'cases': (str(d.get('cases') or '–'), ''),
             'ch': ('+'.join(d.get('channels') or []), 'dim'),
             'lab': (', '.join(d.get('labels') or []) + (' (regions)' if d.get('regions') else ''), ''),
             'stage': (' '.join(('✓' if d.get(k) else '·') for k in ('raw', 'pre', 'res')) + '  ', ''),
             'cfg': (', '.join(d.get('configs') or []) or '–', 'dim'),
             'sp': (str(d['splits']) if d.get('splits') else '–', 'dim'),
             'exp': (str(len(exps)) if exps else '–', ''),
             'folds': (f'{sum(f.state == "done" for f in fl)}/{sum(f.state in RUNNING for f in fl)}/{len(fl)}' if fl else '–',
                       'run' if any(f.state in RUNNING for f in fl) else '')}
        if best:
            c['best'] = (f'{best[0]:.4f} {short_trainer(best[2][2])} ({best[1]}f)', 'ok')
        rows.append((c, ds_id))
    L = [Line(('Datasets', 'head'), ('  union of nnUNet_raw / nnUNet_preprocessed / nnUNet_results  (Enter: matrix for dataset)', 'dim'))]
    return L + table(cols, rows, width)


EV_STYLE = {'START': 'run', 'DONE': 'ok', 'FAIL': 'err', 'GIVE UP': 'err', 'SKIP': 'dim', 'WAIT': 'warn'}


def view_sched(s, ui, width):
    L = []
    if not s.runs:
        return [Line((f'no scheduler runs found in {s.cfg.runs}', 'dim'))]
    for r in s.runs[-6:][::-1]:
        st = ('● running', 'ok') if r.alive else (('■ finished', 'dim') if r.finished else ('■ dead', 'warn'))
        L.append(Line((f'{r.name} ', 'bold'), st, (f'  pid {r.pid}  slots {r.slots}  jobs {len(r.jobs)}  '
                                                  f'queued {len(r.queue)}  failed {len(r.failed)}', 'dim')))
    r = s.run
    L.append(Line(''))
    if r.queue:
        L.append(Line((f'Queue of {r.name}', 'head'), (f'  {len(r.queue)} pending, next first', 'dim')))
        for i, q in enumerate(r.queue[:12]):
            L.append(Line((f'  {i + 1:>2}. ', 'dim'), (f'D{q[0]} {q[1]} {short_trainer(q[2])} fold {q[3]}', 'acc')))
        if len(r.queue) > 12:
            L.append(Line((f'      … {len(r.queue) - 12} more', 'dim')))
        L.append(Line(''))
    L.append(Line((f'status.log of {r.name}', 'head'), ('  newest first', 'dim')))
    for ln in reversed(r.lines[-300:]):
        m = re.match(r'^(\S+ \S+) (START|DONE|FAIL|GIVE UP|SKIP|WAIT)?(.*)$', ln)
        if m:
            ev = m.group(2) or ''
            L.append(Line((m.group(1)[5:] + ' ', 'dim'), (ev, EV_STYLE.get(ev, 'bold')), (m.group(3), '')))
        else:
            L.append(Line((ln, '')))
    return L


def view_detail(s, f, width):
    now = s.now
    L = []
    g, st = STATE_STYLE.get(f.state, ('?', ''))
    L.append(Line((f' {g} {f.state.upper()} ', st), ('  ', ''), (f'Dataset{f.ds_id:03d}_{f.ds_name}', 'head'),
                  (f'  {f.trainer}__{f.plans}__{f.config}  fold {f.fold}', 'bold')))
    L.append(Line((f'   {f.path or "(no fold directory yet)"}', 'dim')))
    L.append(Line(''))

    def kv(k, v, style=''):
        return [(f'{k:>12}  ', 'dim'), (str(v), style)]

    n, done = f.n_total, f.done_epochs
    rows = []
    rows.append(kv('progress', bar(f.progress, 30) + f' {f.progress * 100:5.1f}%   epoch {done}/{n}'
                   + ('' if f.num_epochs else ' (assumed)'), st))
    if f.state == 'validating':
        rows.append(kv('validation', f'{f.n_pred}/{f.n_val or "?"} cases predicted', 'run'))
    if f.med:
        last = next((e['time'] for e in reversed(f.epochs) if e.get('time')), None)
        rows.append(kv('speed', f'{f.med:.0f} s/epoch' + (' (estimated from sibling folds)' if f.med_est else ' (median of last 10)')
                       + (f', last {last:.0f} s' if last else '') + (f', {f.dbg["iters"]} it/epoch' if f.dbg.get('iters') else '')))
    if f.remaining is not None and f.state in RUNNING:
        rows.append(kv('ETA', f'{fmt_dur(f.remaining)}  → {datetime.fromtimestamp(f.eta).strftime("%a %Y-%m-%d %H:%M")}'
                       + '  (+ validation)', 'bold'))
    elif f.remaining is not None and f.state != 'done':
        rows.append(kv('remaining', f'~{fmt_dur(f.remaining)} of training once started/resumed', 'dim'))
    if f.cur_start and f.state in RUNNING:
        rows.append(kv('cur. epoch', f'{f.cur_epoch} running for {fmt_dur(now - f.cur_start)}'))
    if f.last_write:
        rows.append(kv('log updated', f'{fmt_dur(now - f.last_write)} ago ({fmt_when(f.last_write, now)})'))
    for r in rows:
        L.append(Line(*r))
    L.append(Line(''))

    # metrics
    completed = [e for e in f.epochs if e.get('time') is not None or e.get('dice')]
    last = completed[-1] if completed else {}
    best_ep = next((e['ep'] for e in reversed(f.epochs) if e.get('best') is not None), None)
    m = []
    if f.val_dice is not None:
        m.append(kv('final Dice', f'{f.val_dice:.4f}  (validation/summary.json)', 'ok'))
    m.append(kv('EMA dice', f'best {fmt_f(f.best_ema, 4)}' + (f' @ep {best_ep}' if best_ep is not None else '')
                + f'   current {fmt_f(f.ema, 4)}'))
    if last:
        dice = last.get('dice') or []
        m.append(kv('last epoch', f'ep {last["ep"]}: pseudo dice [' + ', '.join(fmt_f(d, 3) for d in dice)
                    + f']  train {fmt_f(last.get("tl"), 4)}  val {fmt_f(last.get("vl"), 4)}'))
    if f.lr is not None:
        m.append(kv('lr', f'{f.lr:g}'))
    for r in m:
        L.append(Line(*r))
    w = max(10, width - 26)
    if len(completed) >= 2:
        L.append(Line(''))
        series = [('EMA dice', [e.get('ema') for e in f.epochs], 'ok'),
                  ('pseudo dice', [nanmean(e.get('dice') or []) for e in f.epochs], 'run'),
                  ('train loss', [e.get('tl') for e in f.epochs], 'warn'),
                  ('val loss', [e.get('vl') for e in f.epochs], 'acc'),
                  ('epoch time', [e.get('time') for e in f.epochs], 'dim')]
        for name, vals, sty in series:
            vv = [v for v in vals if v is not None and v == v]
            if not vv:
                continue
            L.append(Line((f'{name:>12}  ', 'dim'), (spark(vals, w), sty),
                          (f' {fmt_f(min(vv), 3)}…{fmt_f(max(vv), 3)}', 'dim')))
    L.append(Line(''))

    # system / run
    sysr = []
    if f.proc:
        p = f.proc
        sysr.append(kv('process', f'pid {p.pid}, up {fmt_dur(now - p.start)}, {p.n_workers} workers'
                       + (f', {p.rss / 2**30:.1f} GiB RSS' if p.rss else '') + (' (resumed --c)' if p.resumed else '')))
        env = '  '.join(f'{k}={v}' for k, v in p.env.items())
        if env:
            sysr.append(kv('env', env, 'dim'))
    gname = f.dbg.get('gpu_name')
    if f.gpu_phys or gname:
        sysr.append(kv('GPU', (f'nvidia-smi #{",".join(map(str, f.gpu_phys))} ' if f.gpu_phys else '') + (f'({gname})' if gname else '')
                       + (f'  ≠ CUDA_VISIBLE_DEVICES={f.proc.env.get("CUDA_VISIBLE_DEVICES")}: CUDA and nvidia-smi enumerate GPUs '
                          'differently, set CUDA_DEVICE_ORDER=PCI_BUS_ID' if f.gpu_mismatch else ''),
                       'err' if f.gpu_mismatch else ''))
    if f.dbg.get('host'):
        sysr.append(kv('host', f.dbg['host'] + ('' if f.dbg['host'] == LOCAL_HOST else '  (not this machine)'), 'dim'))
    if f.dbg.get('patch'):
        sysr.append(kv('setup', f'patch {f.dbg["patch"]}, batch {f.dbg.get("batch")}', 'dim'))
    ck = []
    for nm, has, mt in (('final', f.has_final, f.final_mtime), ('latest', f.has_latest, f.latest_mtime), ('best', f.has_best, f.best_mtime)):
        if has:
            ck.append(f'{nm} ({fmt_dur(now - mt)} ago)')
    sysr.append(kv('checkpoints', ', '.join(ck) or 'none', 'dim'))
    if f.sched:
        j = f.sched
        sysr.append(kv('scheduler', f'{j["run"]}: last {j.get("ev")} {fmt_when(j.get("ts"), now)}'
                       + (f' on GPU {j["gpu"]}' if j.get('gpu') else '')
                       + (f' (CUDA order, = nvidia-smi #{",".join(map(str, f.gpu_phys))})' if f.gpu_mismatch and j.get('gpu') else '')
                       + f', tries {j.get("tries")}'
                       + (f', exit {j["exit"]}' if j.get('exit') else '')))
        if j.get('logf'):
            sysr.append(kv('sched. log', str(j['logf']), 'dim'))
    if f.sched_error:
        sysr.append(kv('error', f.sched_error, 'err'))
    if f.log_path:
        sysr.append(kv('training log', str(f.log_path), 'dim'))
    if f.path and (f.path / 'progress.png').exists():
        sysr.append(kv('plot', str(f.path / 'progress.png'), 'dim'))
    for r in sysr:
        L.append(Line(*r))
    if f.tail:
        L.append(Line(''))
        L.append(Line(('log tail', 'head'), ('  (o: open log in pager)', 'dim')))
        for ts, msg in f.tail[-12:]:
            L.append(Line((f'  {datetime.fromtimestamp(ts).strftime("%m-%d %H:%M:%S") if ts else "":>14}  ', 'dim'), (msg, '')))
    return L


def header(s, ui):
    now = s.now
    c = s.counts
    run = sum(c.get(k, 0) for k in ('training', 'validating', 'starting'))
    l1 = [(' nnU-Net ', 'title'), (f' {LOCAL_HOST}  {datetime.fromtimestamp(now).strftime("%a %H:%M:%S")}  ', 'bold'),
          (str(s.cfg.results).replace(str(Path.home()), '~', 1), 'dim')]
    if s.disk:
        free = s.disk[0] / s.disk[1]
        l1.append((f'  disk {s.disk[0] / 1e9:,.0f}G free ({free * 100:.0f}%)', 'warn' if free < 0.1 else 'dim'))
    if s.load is not None:
        l1.append((f'  load {s.load:.1f}/{s.ncpu}', 'warn' if s.load > (s.ncpu or 1) else 'dim'))
    if s.mem_avail is not None:
        l1.append((f'  RAM {s.mem_avail / 2**30:.0f}G avail', 'dim'))
    l2 = [(f' ▶ {run} running ', 'run' if run else 'dim')]
    for k, lbl in (('queued', 'queued'), ('done', 'done'), ('stopped', 'interrupted'), ('retrying', 'retrying'),
                   ('failed', 'failed'), ('stalled', 'stalled'), ('remote', 'other host')):
        if c.get(k):
            g, st = STATE_STYLE[k]
            l2.append((f' {g} {c[k]} {lbl} ', st))
    r = s.run
    if r:
        l2.append(('│ ', 'dim'))
        l2.append((f'sched {r.name} ', 'bold'))
        l2.append(('● alive' if r.alive else '■ ' + ('finished' if r.finished else 'not running'), 'ok' if r.alive else 'dim'))
        if r.alive:
            busy = sum(1 for f in s.folds if f.proc and f.sched and f.sched.get('run') == r.name)
            l2.append((f' {busy}/{r.slots} slots ', 'dim'))
            if r.waiting:
                l2.append((f' waiting VRAM: GPU {",".join(sorted(r.waiting))}', 'warn'))
    if s.drain:
        work, unknown = s.drain
        l2.append(('│ ', 'dim'))
        l2.append((f'all queued work done ≈ {fmt_dur(work)}' + (f' (+{unknown} unestimated)' if unknown else '')
                   + f' → {fmt_when(now + work, now)}', 'bold'))
    return [Line(*l1), Line(*l2)]


VIEWS = [('Jobs', view_jobs), ('Matrix', view_matrix), ('Datasets', view_datasets), ('Scheduler', view_sched)]

# ════════════════════════════ curses UI ════════════════════════════


class UIState:
    def __init__(self):
        self.view = 0
        self.cursor = [0] * len(VIEWS)
        self.top = [0] * len(VIEWS)
        self.show_all = False
        self.filter = ''
        self.exp_filter = None
        self.ds_filter = None
        self.detail = None       # fold key
        self.detail_top = 0
        self.editing = False
        self.msg = ''


STYLE_DEF = {'ok': curses.COLOR_GREEN, 'run': curses.COLOR_CYAN, 'warn': curses.COLOR_YELLOW, 'err': curses.COLOR_RED,
             'acc': curses.COLOR_MAGENTA, 'head': curses.COLOR_BLUE}


class App:
    def __init__(self, scr, cfg):
        self.scr, self.cfg = scr, cfg
        self.ui = UIState()
        self.cache = FileCache()
        self.snap = None
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.dirty = threading.Event()
        self.err = None
        curses.curs_set(0)
        try:
            curses.use_default_colors()
            bg = -1
        except curses.error:
            bg = curses.COLOR_BLACK
        self.attr = {'': curses.A_NORMAL, 'bold': curses.A_BOLD, 'dim': curses.A_DIM}
        if curses.has_colors():
            for i, (k, col) in enumerate(STYLE_DEF.items(), start=1):
                curses.init_pair(i, col, bg)
                self.attr[k] = curses.color_pair(i)
            self.attr['head'] |= curses.A_BOLD
            self.attr['err'] |= curses.A_BOLD
            curses.init_pair(10, curses.COLOR_BLACK, curses.COLOR_CYAN)
            self.attr['title'] = curses.color_pair(10) | curses.A_BOLD
        else:
            self.attr.update({k: curses.A_BOLD for k in STYLE_DEF})
            self.attr['title'] = curses.A_REVERSE
        scr.timeout(250)
        scr.keypad(True)
        threading.Thread(target=self.collector, daemon=True).start()

    def collector(self):
        while True:
            try:
                snap = collect(self.cfg, self.cache)
                with self.lock:
                    self.snap, self.err = snap, None
            except Exception as e:  # keep the UI alive, show the error
                import traceback
                with self.lock:
                    self.err = f'{type(e).__name__}: {e} @ {traceback.extract_tb(e.__traceback__)[-1].lineno}'
            self.dirty.set()
            self.wake.wait(self.cfg.interval)
            self.wake.clear()

    # drawing -------------------------------------------------------------------------------
    def put(self, y, x, text, style, maxw, extra=0):
        if maxw <= 0:
            return 0
        text = text[:maxw]
        try:
            self.scr.addstr(y, x, text, self.attr.get(style, 0) | extra)
        except curses.error:
            pass
        return len(text)

    def draw_line(self, y, line, w, sel=False):
        x = 0
        ex = curses.A_REVERSE if sel else 0
        for t, st in line.segs:
            if x >= w:
                break
            x += self.put(y, x, t, st, w - x, ex)
        if sel and x < w:
            self.put(y, x, ' ' * (w - x), '', w - x, ex)

    def body_lines(self, s, w):
        ui = self.ui
        if ui.detail:
            f = next((f for f in s.folds if f.key == ui.detail), None)
            return view_detail(s, f, w) if f else [Line(('job disappeared', 'warn'))]
        return VIEWS[ui.view][1](s, ui, w)

    def draw(self):
        scr, ui = self.scr, self.ui
        h, w = scr.getmaxyx()
        scr.erase()
        with self.lock:
            s, err = self.snap, self.err
        if s is None:
            self.put(0, 0, 'collecting… ' + (err or ''), 'dim', w)
            scr.refresh()
            return
        y = 0
        for ln in header(s, ui):
            self.draw_line(y, ln, w)
            y += 1
        # tabs
        x = 0
        for i, (name, _) in enumerate(VIEWS):
            active = i == ui.view and not ui.detail
            x += self.put(y, x, f' {i + 1} {name} ', 'title' if active else 'dim', w - x)
        if ui.detail:
            x += self.put(y, x, ' ⏎ Details ', 'title', w - x)
        flt = []
        if ui.exp_filter:
            flt.append(f'exp D{ui.exp_filter[0]} {ui.exp_filter[1]} {short_trainer(ui.exp_filter[2])}')
        if ui.ds_filter is not None:
            flt.append(f'dataset {ui.ds_filter}')
        if ui.filter or ui.editing:
            flt.append(f'/{ui.filter}' + ('▏' if ui.editing else ''))
        if flt:
            self.put(y, x + 2, 'filter: ' + '  '.join(flt) + ('' if ui.editing else '  (Esc clears)'), 'warn', w - x - 2)
        y += 1
        top_y = y + 1
        body_h = h - top_y - 1
        lines = self.body_lines(s, w)
        if ui.detail:
            ui.detail_top = max(0, min(ui.detail_top, len(lines) - body_h))
            vis = lines[ui.detail_top:ui.detail_top + body_h]
            for i, ln in enumerate(vis):
                self.draw_line(top_y + i, ln, w)
        else:
            sel_idx = [i for i, ln in enumerate(lines) if ln.item is not None]
            v = ui.view
            ui.cursor[v] = max(0, min(ui.cursor[v], len(sel_idx) - 1)) if sel_idx else 0
            cur_line = sel_idx[ui.cursor[v]] if sel_idx else 0
            top = ui.top[v]
            if cur_line < top:
                top = cur_line
            if cur_line >= top + body_h:
                top = cur_line - body_h + 1
            top = max(0, min(top, max(0, len(lines) - body_h)))
            if cur_line < top + 1 and top > 0:  # keep a table header visible when possible
                top = max(0, cur_line - 1)
            ui.top[v] = top
            for i, ln in enumerate(lines[top:top + body_h]):
                self.draw_line(top_y + i, ln, w, sel=bool(sel_idx) and top + i == cur_line)
            if len(lines) > body_h:
                ind = f' ↕ {top + 1}-{min(len(lines), top + body_h)}/{len(lines)} '
                self.put(top_y - 1, max(0, w - len(ind)), ind, 'dim', len(ind))
        # footer
        if ui.detail:
            keys = '↑↓ scroll  n/p next/prev job  o log  e sched log  q/Esc back'
        else:
            keys = '1-4/Tab view  ↑↓ move  ⏎ open  a all/active  / filter  o log  e sched log  r refresh  q quit'
        foot = ui.msg or (f'⚠ {err}' if err else keys)
        self.put(h - 1, 0, fit(' ' + foot, w - 1), 'warn' if (ui.msg or err) else 'dim', w - 1)
        age = time.time() - s.now
        self.put(h - 1, max(0, w - 14), f' upd {fmt_dur(age):>4} ', 'dim', 13)
        scr.refresh()

    # input ---------------------------------------------------------------------------------
    def selected(self):
        s, ui = self.snap, self.ui
        if s is None:
            return None
        if ui.detail:
            return next((f for f in s.folds if f.key == ui.detail), None)
        h, w = self.scr.getmaxyx()
        lines = VIEWS[ui.view][1](s, ui, w)
        items = [ln.item for ln in lines if ln.item is not None]
        return items[ui.cursor[ui.view]] if items and ui.cursor[ui.view] < len(items) else None

    def job_list(self):
        s, ui = self.snap, self.ui
        jobs = [f for f in s.folds if matches(f, ui) and (ui.show_all or f.state not in ('done', 'empty'))]
        return jobs or [f for f in s.folds if matches(f, ui)]

    def pager(self, path):
        if not path or not Path(path).exists():
            self.ui.msg = 'no log file for this job'
            return
        curses.endwin()
        pager = os.environ.get('PAGER', 'less')
        cmd = [pager, '+G', '-R', str(path)] if 'less' in pager else [pager, str(path)]
        try:
            subprocess.call(cmd)
        except OSError as e:
            self.ui.msg = f'cannot run {pager}: {e}'
        self.scr.refresh()

    def key(self, k):
        ui = self.ui
        ui.msg = ''
        h, w = self.scr.getmaxyx()
        page = max(1, h - 6)
        if ui.editing:
            if k in (27,):
                ui.editing, ui.filter = False, ''
            elif k in (10, 13, curses.KEY_ENTER):
                ui.editing = False
            elif k in (curses.KEY_BACKSPACE, 127, 8):
                ui.filter = ui.filter[:-1]
            elif 32 <= k < 127:
                ui.filter += chr(k)
            ui.cursor[ui.view] = 0
            return True
        if k in (ord('q'), 27, curses.KEY_LEFT, ord('h')):
            if ui.detail:
                ui.detail = None
            elif k == 27 and (ui.filter or ui.exp_filter or ui.ds_filter is not None):
                ui.filter, ui.exp_filter, ui.ds_filter = '', None, None
            elif k == ord('q'):
                return False
            return True
        if k == ord('r'):
            self.wake.set()
            ui.msg = 'refreshing…'
        elif k in (ord('o'), ord('e')):
            f = self.selected()
            if isinstance(f, Fold):
                self.pager(f.log_path if k == ord('o') else (f.sched or {}).get('logf'))
            else:
                ui.msg = 'select a job first'
        if ui.detail:
            if k in (curses.KEY_DOWN, ord('j')):
                ui.detail_top += 1
            elif k in (curses.KEY_UP, ord('k')):
                ui.detail_top = max(0, ui.detail_top - 1)
            elif k == curses.KEY_NPAGE:
                ui.detail_top += page
            elif k == curses.KEY_PPAGE:
                ui.detail_top = max(0, ui.detail_top - page)
            elif k in (ord('n'), ord('p'), curses.KEY_RIGHT):
                jobs = self.job_list()
                keys = [f.key for f in jobs]
                i = keys.index(ui.detail) if ui.detail in keys else -1
                i = (i + (-1 if k == ord('p') else 1)) % len(keys)
                ui.detail, ui.detail_top = keys[i], 0
            return True
        v = ui.view
        if k in (ord('1'), ord('2'), ord('3'), ord('4')):
            ui.view = k - ord('1')
        elif k == 9:
            ui.view = (ui.view + 1) % len(VIEWS)
        elif k == curses.KEY_BTAB:
            ui.view = (ui.view - 1) % len(VIEWS)
        elif k in (curses.KEY_DOWN, ord('j')):
            ui.cursor[v] += 1
        elif k in (curses.KEY_UP, ord('k')):
            ui.cursor[v] = max(0, ui.cursor[v] - 1)
        elif k == curses.KEY_NPAGE:
            ui.cursor[v] += page
        elif k == curses.KEY_PPAGE:
            ui.cursor[v] = max(0, ui.cursor[v] - page)
        elif k in (ord('g'), curses.KEY_HOME):
            ui.cursor[v] = 0
        elif k in (ord('G'), curses.KEY_END):
            ui.cursor[v] = 10 ** 6
        elif k == ord('a'):
            ui.show_all = not ui.show_all
        elif k == ord('/'):
            ui.editing, ui.filter = True, ''
        elif k in (10, 13, curses.KEY_ENTER, curses.KEY_RIGHT, ord('l')):
            item = self.selected()
            if isinstance(item, Fold):
                ui.detail, ui.detail_top = item.key, 0
            elif isinstance(item, tuple):   # experiment -> its folds
                ui.exp_filter, ui.show_all, ui.view, ui.cursor[0] = item, True, 0, 0
            elif isinstance(item, int):     # dataset -> matrix
                ui.ds_filter, ui.view, ui.cursor[1] = item, 1, 0
        return True

    def run(self):
        last = 0
        while True:
            if self.dirty.is_set() or time.time() - last > 1:
                self.dirty.clear()
                self.draw()
                last = time.time()
            k = self.scr.getch()
            if k == -1:
                continue
            if k == curses.KEY_RESIZE:
                self.draw()
                continue
            if not self.key(k):
                return
            self.draw()


# ════════════════════════════ plain-text snapshot (--once) ════════════════════════════

ANSI = {'ok': '32', 'run': '36', 'warn': '33', 'err': '1;31', 'acc': '35', 'head': '1;34', 'bold': '1', 'dim': '2', 'title': '1;7'}


def print_once(cfg, color):
    s = collect(cfg, FileCache())
    w = shutil.get_terminal_size((160, 50)).columns
    ui = UIState()

    def out(lines):
        for ln in lines:
            if color:
                print(''.join(f'\033[{ANSI[st]}m{t}\033[0m' if st in ANSI else t for t, st in ln.segs).rstrip())
            else:
                print(ln.text().rstrip())

    out(header(s, ui))
    print()
    out(view_jobs(s, ui, w))
    print()
    out(view_matrix(s, ui, w))


# ════════════════════════════ main ════════════════════════════


def load_env_file(path):
    try:
        text = path.read_text()
    except OSError:
        return
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        k, v = line.split('=', 1)
        k = k.strip()
        if k.startswith('export '):
            k = k[7:].strip()
        os.environ.setdefault(k, v.strip().strip('"').strip("'"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--results', help='nnUNet_results (default: $nnUNet_results or from --env)')
    ap.add_argument('--runs', help='train_all.sh run directory (default: ./train_runs next to this script)')
    ap.add_argument('--env', default=str(HERE / '.env'), help='env file with nnUNet_* paths, used for unset vars')
    ap.add_argument('--interval', type=float, default=10, help='refresh interval in seconds (default 10)')
    ap.add_argument('--no-gpu', action='store_true', help='do not call nvidia-smi')
    ap.add_argument('--once', action='store_true', help='print a plain-text snapshot and exit')
    ap.add_argument('--no-color', action='store_true')
    a = ap.parse_args()
    load_env_file(Path(a.env))

    class Cfg:
        pass

    cfg = Cfg()
    res = a.results or os.environ.get('nnUNet_results')
    if not res:
        sys.exit('nnUNet_results is not set (export it, put it in .env, or pass --results)')
    cfg.results = Path(res)
    cfg.raw = Path(os.environ['nnUNet_raw']) if os.environ.get('nnUNet_raw') else None
    cfg.pre = Path(os.environ['nnUNet_preprocessed']) if os.environ.get('nnUNet_preprocessed') else None
    cfg.runs = Path(a.runs) if a.runs else next((p for p in (Path.cwd() / 'train_runs', HERE / 'train_runs') if p.is_dir()),
                                                HERE / 'train_runs')
    cfg.interval = max(1.0, a.interval)
    cfg.gpu = not a.no_gpu and shutil.which('nvidia-smi') is not None
    if a.once or not sys.stdout.isatty():
        print_once(cfg, color=sys.stdout.isatty() and not a.no_color)
        return
    os.environ.setdefault('ESCDELAY', '25')
    # uv-managed (python-build-standalone) Pythons ship an ncurses that does not search the
    # distro's terminfo dirs -> "setupterm: could not find terminfo database". Point it there.
    if 'TERMINFO' not in os.environ:
        dirs = [d for d in os.environ.get('TERMINFO_DIRS', '').split(':') if d]
        dirs += [d for d in ('/etc/terminfo', '/lib/terminfo', '/usr/share/terminfo', '/usr/lib/terminfo')
                 if os.path.isdir(d) and d not in dirs]
        if dirs:
            os.environ['TERMINFO_DIRS'] = ':'.join(dirs)
    curses.wrapper(lambda scr: App(scr, cfg).run())


if __name__ == '__main__':
    main()
