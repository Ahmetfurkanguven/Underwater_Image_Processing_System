import React, { useState, useEffect, useCallback, useRef } from 'react';
import {
  Layers, Image as ImageIcon, BarChart2, Play, ChevronDown,
  ChevronUp, Download, Loader, RefreshCw, SlidersHorizontal,
  Database, Info, CheckCircle2, Clock, ArrowRight, Search, ChevronsDown,
  UploadCloud, AlertCircle, RotateCcw,
} from 'lucide-react';

const API = 'http://localhost:8000/api/processing';

// ── Filter config ─────────────────────────────────────────────────────────────
const FILTER_NAMES = ['None', 'CLAHE', 'DCP + Guided Filter', 'Bilateral Filter', 'Gray World'];

const PARAM_META = {
  'CLAHE': [
    { key: 'clip_limit',     label: 'Clip Limit', type: 'float', min: 0.5, max: 8.0,  step: 0.1,  default: 2.0 },
    { key: 'tile_grid_size', label: 'Grid Size',  type: 'select',
      options: [[4,4],[8,8],[16,16]], labelFn: v => `${v[0]}×${v[1]}`, default: [8,8] },
  ],
  'DCP + Guided Filter': [
    { key: 'patch_size', label: 'Patch Size', type: 'int',   min: 5,    max: 31,   step: 2,    default: 15   },
    { key: 'omega',      label: 'Omega (ω)',  type: 'float', min: 0.5,  max: 1.0,  step: 0.01, default: 0.95 },
    { key: 't0',         label: 'T₀ Min',    type: 'float', min: 0.01, max: 0.30, step: 0.01, default: 0.10 },
  ],
  'Bilateral Filter': [
    { key: 'd',           label: 'Diameter',  type: 'int', min: 3,  max: 15,  step: 2, default: 7  },
    { key: 'sigma_color', label: 'σ Color',   type: 'int', min: 10, max: 150, step: 5, default: 50 },
    { key: 'sigma_space', label: 'σ Space',   type: 'int', min: 10, max: 150, step: 5, default: 50 },
  ],
  'Gray World': [],
  'None': [],
};

// DL karşılaştırma yöntemleri (tez güncel: UGAN iptal → U-Shape Transformer).
// "offline": tezdeki hazır çıktılar diskten sunulur (canlı inference yok).
const DL_MODELS = [
  { id: 'FunIE-GAN',  label: 'FUnIE-GAN',           year: '2019', enabled: true,  mode: 'live'    },
  { id: 'Water-Net',  label: 'Water-Net',            year: '2019', enabled: true,  mode: 'offline' },
  { id: 'U-Shape',    label: 'U-Shape Transformer',  year: '2023', enabled: true,  mode: 'offline' },
];

const DS_CONFIG = {
  EUVP:   { label: 'EUVP', color: '#4facfe', icon: '🌊' },
  UIEB:   { label: 'UIEB', color: '#00f260', icon: '🐠' },
  random: { label: 'Random', color: '#a78bfa', icon: '🎲' },
};

function defaultParams(name) {
  return Object.fromEntries((PARAM_META[name] || []).map(m => [m.key, m.default]));
}

// ── Small helpers ─────────────────────────────────────────────────────────────
function MetricChip({ label, value, suffix = '', good = null }) {
  const color = good == null ? 'var(--accent-cyan)'
    : good ? '#00f260' : '#ff6b6b';
  return (
    <div style={{
      background: 'rgba(0,0,0,0.35)', borderRadius: 7,
      padding: '0.3rem 0.5rem', textAlign: 'center', minWidth: 0,
    }}>
      <div style={{ fontSize: '0.6rem', color: 'var(--text-secondary)', marginBottom: 2 }}>{label}</div>
      <div style={{ fontSize: '0.85rem', fontWeight: 700, color: value == null ? 'var(--text-secondary)' : color }}>
        {value == null ? '—' : (typeof value === 'number'
          ? (value < 2 ? value.toFixed(3) : value.toFixed(2))
          : value)}
        {value != null && suffix && <span style={{ fontSize: '0.65rem', color: 'var(--text-secondary)', marginLeft: 2 }}>{suffix}</span>}
      </div>
    </div>
  );
}

function DatasetBadge({ dataset }) {
  const cfg = DS_CONFIG[dataset] || { label: dataset, color: 'var(--accent-blue)' };
  return (
    <span style={{
      fontSize: '0.65rem', padding: '0.18rem 0.55rem', borderRadius: 20,
      background: `${cfg.color}18`, color: cfg.color,
      border: `1px solid ${cfg.color}30`, fontWeight: 600,
      letterSpacing: '0.03em', flexShrink: 0,
    }}>
      {cfg.icon} {cfg.label}
    </span>
  );
}

// ── ParamSlider ───────────────────────────────────────────────────────────────
function ParamSlider({ meta, value, onChange }) {
  if (meta.type === 'select') {
    return (
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.4rem' }}>
        <label style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', width: 72, flexShrink: 0 }}>
          {meta.label}
        </label>
        <select value={JSON.stringify(value)} onChange={e => onChange(JSON.parse(e.target.value))}
          style={{
            flex: 1, padding: '0.25rem 0.5rem',
            background: 'rgba(0,0,0,0.4)', color: 'var(--text-primary)',
            border: '1px solid var(--glass-border)', borderRadius: 6,
            fontFamily: 'inherit', fontSize: '0.8rem', outline: 'none',
          }}>
          {meta.options.map(opt => (
            <option key={JSON.stringify(opt)} value={JSON.stringify(opt)}>
              {meta.labelFn(opt)}
            </option>
          ))}
        </select>
      </div>
    );
  }
  const num = Number(value) || meta.default;
  return (
    <div style={{ marginBottom: '0.4rem' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '0.2rem' }}>
        <label style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>{meta.label}</label>
        <span style={{ fontSize: '0.7rem', color: 'var(--accent-cyan)', fontFamily: 'monospace' }}>
          {num.toFixed(meta.step < 1 ? 2 : 0)}
        </span>
      </div>
      <input type="range" min={meta.min} max={meta.max} step={meta.step} value={num}
        onChange={e => onChange(meta.type === 'int' ? parseInt(e.target.value) : parseFloat(e.target.value))}
        style={{ width: '100%', accentColor: 'var(--accent-cyan)', cursor: 'pointer' }}
      />
    </div>
  );
}

// ── FilterSlot ────────────────────────────────────────────────────────────────
const SLOT_COLORS = {
  'CLAHE':              'var(--accent-cyan)',
  'DCP + Guided Filter':'var(--accent-blue)',
  'Bilateral Filter':   '#a78bfa',
  'Gray World':         'var(--accent-green)',
  'None':               'var(--text-secondary)',
};

function FilterSlot({ index, slot, onChange }) {
  const [open, setOpen] = useState(false);
  const metas = PARAM_META[slot.name] || [];
  const color = SLOT_COLORS[slot.name] || 'var(--text-secondary)';

  return (
    <div style={{
      background: 'rgba(255,255,255,0.025)', borderRadius: 10,
      border: `1px solid ${slot.name !== 'None' ? color + '45' : 'var(--glass-border)'}`,
      overflow: 'hidden', transition: 'border-color 0.25s',
    }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', padding: '0.55rem 0.7rem' }}>
        {/* step badge */}
        <div style={{
          width: 22, height: 22, borderRadius: 6,
          background: `${color}20`, color,
          display: 'flex', alignItems: 'center', justifyContent: 'center',
          fontSize: '0.68rem', fontWeight: 800, flexShrink: 0,
        }}>{index + 1}</div>

        <select value={slot.name}
          onChange={e => { onChange({ name: e.target.value, params: defaultParams(e.target.value) }); setOpen(false); }}
          style={{
            flex: 1, padding: '0.28rem 0.45rem',
            background: 'rgba(0,0,0,0.5)', color: slot.name !== 'None' ? color : 'var(--text-secondary)',
            border: 'none', borderRadius: 6, fontFamily: 'inherit',
            fontSize: '0.83rem', fontWeight: 500, outline: 'none', cursor: 'pointer',
          }}>
          {FILTER_NAMES.map(f => <option key={f} value={f}>{f}</option>)}
        </select>

        {metas.length > 0 && (
          <button onClick={() => setOpen(v => !v)} style={{
            background: 'none', border: 'none', cursor: 'pointer',
            color: open ? color : 'var(--text-secondary)', padding: '0.2rem',
            display: 'flex', alignItems: 'center', transition: 'color 0.2s',
          }}>
            {open ? <ChevronUp size={14} /> : <ChevronDown size={14} />}
          </button>
        )}
      </div>

      {open && metas.length > 0 && (
        <div style={{ padding: '0 0.7rem 0.6rem', borderTop: '1px solid var(--glass-border)' }}>
          <div style={{ paddingTop: '0.6rem' }}>
            {metas.map(m => (
              <ParamSlider key={m.key} meta={m}
                value={slot.params[m.key] ?? m.default}
                onChange={v => onChange({ ...slot, params: { ...slot.params, [m.key]: v } })}
              />
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

// ── ImagePane ─────────────────────────────────────────────────────────────────
function ImagePane({ title, src, metrics, accent = 'var(--accent-cyan)',
  datasetBadge = null, hasRef = null, elapsed = null, disabled = false }) {

  const metricDefs = [
    { k: 'psnr',  label: 'PSNR',  suffix: 'dB' },
    { k: 'ssim',  label: 'SSIM',  suffix: ''   },
    { k: 'uiqm',  label: 'UIQM',  suffix: ''   },
    { k: 'uciqe', label: 'UCIQE', suffix: ''   },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: '0.5rem' }}>
      {/* Title row */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.4rem', flexWrap: 'wrap', minHeight: 24 }}>
        <span style={{ fontSize: '0.8rem', fontWeight: 600, color: accent, flex: 1 }}>{title}</span>
        {datasetBadge && <DatasetBadge dataset={datasetBadge} />}
        {elapsed != null && (
          <span style={{ fontSize: '0.62rem', color: 'var(--text-secondary)', display: 'flex', alignItems: 'center', gap: 3 }}>
            <Clock size={10} /> {elapsed} ms
          </span>
        )}
        {hasRef === true  && <span style={{ fontSize: '0.6rem', color: 'var(--accent-green)' }}>● ref</span>}
        {hasRef === false && <span style={{ fontSize: '0.6rem', color: '#ff6b6b' }}>○ no ref</span>}
      </div>

      {/* Image box */}
      <div style={{
        background: '#070a12', borderRadius: 8,
        border: `1px solid ${disabled ? 'var(--glass-border)' : accent + '35'}`,
        aspectRatio: '4/3', overflow: 'hidden',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        position: 'relative',
      }}>
        {disabled ? (
          <div style={{ textAlign: 'center', color: 'var(--text-secondary)' }}>
            <div style={{ fontSize: '1.4rem', marginBottom: '0.3rem' }}>🔒</div>
            <p style={{ fontSize: '0.72rem' }}>Coming Soon</p>
          </div>
        ) : src ? (
          <img src={src} alt={title}
            style={{ width: '100%', height: '100%', objectFit: 'contain' }} />
        ) : (
          <div style={{ textAlign: 'center', color: 'var(--text-secondary)' }}>
            <ImageIcon size={22} style={{ opacity: 0.12, display: 'block', margin: '0 auto 0.3rem' }} />
            <p style={{ fontSize: '0.7rem', opacity: 0.5 }}>No output yet</p>
          </div>
        )}
      </div>

      {/* Metrics */}
      {!disabled && metrics && (
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4,1fr)', gap: '0.3rem' }}>
          {metricDefs.map(({ k, label, suffix }) => (
            <MetricChip key={k} label={label} value={metrics[k]} suffix={suffix} />
          ))}
        </div>
      )}
      {!disabled && !metrics && src && (
        <div style={{ height: 42 }} />  /* placeholder so cards align */
      )}
    </div>
  );
}

// ── Dataset Browser ───────────────────────────────────────────────────────────
const PAGE_SIZE = 80;

function DatasetBrowser({ images, total, counts, selectedPath, onSelect,
  loading, loadingMore, onRefresh, onLoadMore, hasMore,
  activeDs, onDsChange, search, onSearch,
  dropState, setDropState, onDropFile }) {

  const dsButtons = [
    { key: 'EUVP',   label: 'EUVP',   count: counts.EUVP   },
    { key: 'UIEB',   label: 'UIEB',   count: counts.UIEB   },
    { key: 'random', label: 'Random', count: counts.random  },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', height: '100%' }}>

      {/* Header */}
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.65rem' }}>
        <Database size={14} color="var(--accent-blue)" />
        <span style={{ fontSize: '0.82rem', fontWeight: 600, flex: 1 }}>Dataset</span>
        {total > 0 && (
          <span style={{ fontSize: '0.62rem', color: 'var(--text-secondary)' }}>
            {images.length} / {total.toLocaleString()}
          </span>
        )}
        <button onClick={onRefresh} title="Yenile"
          style={{
            background: 'none', border: '1px solid var(--glass-border)',
            borderRadius: 5, cursor: 'pointer', color: 'var(--text-secondary)',
            padding: '0.2rem 0.35rem', display: 'flex', alignItems: 'center',
          }}>
          <RefreshCw size={11} />
        </button>
      </div>

      {/* Dataset selector pills */}
      <div style={{ display: 'flex', gap: '0.3rem', marginBottom: '0.65rem' }}>
        {dsButtons.map(({ key, label, count }) => {
          const cfg = DS_CONFIG[key];
          const active = activeDs === key;
          return (
            <button key={key} onClick={() => onDsChange(key)}
              style={{
                flex: 1, minWidth: 0,
                padding: '0.28rem 0.15rem', borderRadius: 7, cursor: 'pointer',
                fontSize: '0.65rem', fontWeight: active ? 700 : 500,
                border: `1px solid ${active ? cfg.color : 'var(--glass-border)'}`,
                background: active ? `${cfg.color}15` : 'rgba(0,0,0,0.25)',
                color: active ? cfg.color : 'var(--text-secondary)',
                transition: 'all 0.2s', textAlign: 'center', lineHeight: 1.35,
              }}>
              <div>{cfg.icon} {label}</div>
              <div style={{ opacity: 0.75, fontSize: '0.57rem' }}>
                {count != null ? count.toLocaleString() : '…'}
              </div>
            </button>
          );
        })}
      </div>

      {/* Search box — server-side */}
      <div style={{ position: 'relative', marginBottom: '0.6rem' }}>
        <Search size={11} style={{
          position: 'absolute', left: 8, top: '50%', transform: 'translateY(-50%)',
          color: 'var(--text-secondary)', pointerEvents: 'none',
        }} />
        <input
          placeholder="Dosya adıyla ara…"
          value={search}
          onChange={e => onSearch(e.target.value)}
          style={{
            width: '100%', padding: '0.35rem 0.6rem 0.35rem 1.6rem',
            background: 'rgba(0,0,0,0.4)', color: 'var(--text-primary)',
            border: `1px solid ${search ? 'var(--accent-cyan)' : 'var(--glass-border)'}`,
            borderRadius: 6, fontFamily: 'inherit', fontSize: '0.78rem',
            outline: 'none', boxSizing: 'border-box',
            transition: 'border-color 0.2s',
          }}
        />
        {search && (
          <button onClick={() => onSearch('')}
            style={{
              position: 'absolute', right: 6, top: '50%', transform: 'translateY(-50%)',
              background: 'none', border: 'none', cursor: 'pointer',
              color: 'var(--text-secondary)', fontSize: '0.9rem', lineHeight: 1, padding: 0,
            }}>✕</button>
        )}
      </div>

      {/* ── Sürükle-bırak akıllı tanıma ── */}
      {(() => {
        const isOver  = dropState === 'over';
        const isLoad  = dropState === 'loading';
        const errMsg  = dropState && typeof dropState === 'object' ? dropState.error : null;
        const stop = e => { e.preventDefault(); e.stopPropagation(); };
        return (
          <label
            onDragOver={e => { stop(e); if (!isLoad) setDropState('over'); }}
            onDragLeave={e => { stop(e); setDropState(null); }}
            onDrop={e => {
              stop(e);
              const f = e.dataTransfer?.files?.[0];
              if (f) onDropFile(f);
            }}
            style={{
              display: 'block', marginBottom: '0.6rem', padding: '0.55rem',
              borderRadius: 8, cursor: 'pointer', textAlign: 'center',
              border: `1.5px dashed ${errMsg ? '#ff6b6b' : isOver ? 'var(--accent-cyan)' : 'var(--glass-border)'}`,
              background: errMsg ? 'rgba(255,107,107,0.06)'
                       : isOver ? 'rgba(0,242,254,0.08)' : 'rgba(255,255,255,0.02)',
              transition: 'all 0.15s',
            }}>
            <input type="file" accept="image/*" style={{ display: 'none' }}
              onChange={e => { const f = e.target.files?.[0]; if (f) onDropFile(f); e.target.value = ''; }} />
            {isLoad ? (
              <span style={{ fontSize: '0.7rem', color: 'var(--accent-cyan)', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 5 }}>
                <Loader size={12} style={{ animation: 'spin 1s linear infinite' }} /> Tanınıyor…
              </span>
            ) : errMsg ? (
              <span style={{ fontSize: '0.64rem', color: '#ff6b6b', display: 'flex', alignItems: 'flex-start', gap: 5, textAlign: 'left', lineHeight: 1.4 }}>
                <AlertCircle size={13} style={{ flexShrink: 0, marginTop: 1 }} /> {errMsg}
              </span>
            ) : (
              <span style={{ fontSize: '0.68rem', color: isOver ? 'var(--accent-cyan)' : 'var(--text-secondary)', display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 5 }}>
                <UploadCloud size={14} /> Görüntü sürükle-bırak <span style={{ opacity: 0.6 }}>(raw/paired)</span>
              </span>
            )}
          </label>
        );
      })()}

      {/* Thumbnail grid */}
      <div style={{
        flex: 1, overflowY: 'auto',
        display: 'grid', gridTemplateColumns: 'repeat(2,1fr)', gap: '0.35rem',
      }}>
        {loading ? (
          <div style={{ gridColumn: '1/-1', textAlign: 'center', padding: '2rem', color: 'var(--text-secondary)' }}>
            <Loader size={18} style={{ animation: 'spin 1s linear infinite', display: 'block', margin: '0 auto 0.5rem' }} />
            <span style={{ fontSize: '0.75rem' }}>Yükleniyor…</span>
          </div>
        ) : images.length === 0 ? (
          <div style={{ gridColumn: '1/-1', textAlign: 'center', padding: '2rem', color: 'var(--text-secondary)', fontSize: '0.78rem' }}>
            {search ? `"${search}" için sonuç yok` : 'Görüntü bulunamadı'}
          </div>
        ) : (
          <>
            {images.map(img => {
              const active = selectedPath === img.raw_path;
              const color  = DS_CONFIG[img.dataset]?.color || 'var(--accent-cyan)';
              return (
                <div key={img.raw_path} onClick={() => onSelect(img)}
                  style={{
                    cursor: 'pointer', borderRadius: 7, overflow: 'hidden',
                    border: `2px solid ${active ? color : 'transparent'}`,
                    transition: 'border-color 0.15s, transform 0.15s',
                    transform: active ? 'scale(1.02)' : 'scale(1)',
                    position: 'relative',
                  }}>
                  <img src={img.thumbnail} alt={img.name}
                    style={{ width: '100%', aspectRatio: '4/3', objectFit: 'cover', display: 'block' }} />
                  <div style={{
                    position: 'absolute', bottom: 0, left: 0, right: 0,
                    background: 'linear-gradient(transparent, rgba(0,0,0,0.85))',
                    padding: '0.15rem 0.3rem 0.2rem',
                  }}>
                    <p style={{ fontSize: '0.57rem', color: '#ddd', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                      {img.name}
                    </p>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 3 }}>
                      <span style={{ fontSize: '0.5rem', color }}>● {img.dataset}</span>
                      {!img.has_ref && <span style={{ fontSize: '0.48rem', color: '#ff6b6b' }}>no ref</span>}
                    </div>
                  </div>
                </div>
              );
            })}

            {/* Load More butonu */}
            {hasMore && (
              <div style={{ gridColumn: '1/-1', textAlign: 'center', paddingTop: '0.5rem' }}>
                <button onClick={onLoadMore} disabled={loadingMore}
                  style={{
                    width: '100%', padding: '0.45rem',
                    background: 'rgba(255,255,255,0.04)',
                    border: '1px solid var(--glass-border)',
                    borderRadius: 7, cursor: loadingMore ? 'default' : 'pointer',
                    color: 'var(--text-secondary)', fontSize: '0.72rem',
                    display: 'flex', alignItems: 'center', justifyContent: 'center', gap: 5,
                  }}>
                  {loadingMore
                    ? <><Loader size={12} style={{ animation: 'spin 1s linear infinite' }} /> Yükleniyor…</>
                    : <><ChevronsDown size={13} /> Daha fazla yükle ({total - images.length} kaldı)</>}
                </button>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
}

// ── Metrics Comparison Table ──────────────────────────────────────────────────
function MetricsTable({ data, hasRef }) {
  const rows = [
    { key: 'original', label: 'Original (Raw Input)', color: 'var(--text-secondary)', bold: false },
    { key: 'pipeline', label: '⭐ Our Pipeline',        color: 'var(--accent-cyan)',   bold: true  },
    { key: 'FunIE-GAN', label: 'FUnIE-GAN (2019)',          color: 'var(--accent-blue)',   bold: false },
    { key: 'Water-Net', label: 'Water-Net (2019)',           color: '#f472b6',              bold: false },
    { key: 'U-Shape',   label: 'U-Shape Transformer (2023)', color: '#a78bfa',              bold: false },
  ];

  const metrics = hasRef
    ? [{ k: 'psnr', label: 'PSNR ↑ (dB)' }, { k: 'ssim', label: 'SSIM ↑' }, { k: 'uiqm', label: 'UIQM ↑' }, { k: 'uciqe', label: 'UCIQE ↑' }]
    : [{ k: 'uiqm', label: 'UIQM ↑' }, { k: 'uciqe', label: 'UCIQE ↑' }];

  // Find best value per metric for highlighting
  const bestVals = {};
  metrics.forEach(({ k }) => {
    let best = null;
    rows.forEach(r => {
      if (r.disabled) return;
      const v = data[r.key]?.[k];
      if (v != null && (best == null || v > best)) best = v;
    });
    bestVals[k] = best;
  });

  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '0.82rem' }}>
        <thead>
          <tr style={{ borderBottom: '1px solid var(--glass-border)' }}>
            <th style={{ textAlign: 'left', padding: '0.45rem 0.6rem', color: 'var(--text-secondary)', fontWeight: 500, width: '40%' }}>
              Method
            </th>
            {metrics.map(m => (
              <th key={m.k} style={{ textAlign: 'right', padding: '0.45rem 0.6rem', color: 'var(--text-secondary)', fontWeight: 500 }}>
                {m.label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, i) => {
            const m = data[row.key];
            return (
              <tr key={row.key} style={{
                borderTop: '1px solid rgba(255,255,255,0.04)',
                background: row.bold ? 'rgba(0,242,254,0.04)' : (i % 2 === 0 ? 'rgba(255,255,255,0.01)' : 'transparent'),
                opacity: row.disabled ? 0.4 : 1,
              }}>
                <td style={{ padding: '0.45rem 0.6rem', color: row.color, fontWeight: row.bold ? 700 : 400 }}>
                  {row.label}
                  {row.disabled && <span style={{ fontSize: '0.6rem', marginLeft: 6, background: 'rgba(255,255,255,0.08)', borderRadius: 4, padding: '0.1rem 0.4rem' }}>soon</span>}
                </td>
                {metrics.map(({ k }) => {
                  const val = m?.[k];
                  const isBest = val != null && val === bestVals[k];
                  return (
                    <td key={k} style={{ textAlign: 'right', padding: '0.45rem 0.6rem' }}>
                      {val != null ? (
                        <span style={{
                          color: isBest ? '#00f260' : 'var(--text-primary)',
                          fontWeight: isBest ? 700 : 400,
                        }}>
                          {val < 2 ? val.toFixed(3) : val.toFixed(2)}
                          {isBest && <span style={{ marginLeft: 4, fontSize: '0.65rem' }}>★</span>}
                        </span>
                      ) : (
                        <span style={{ color: 'var(--text-secondary)', fontSize: '0.75rem' }}>
                          {row.disabled ? '—' : m ? '—' : '…'}
                        </span>
                      )}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
      {!hasRef && (
        <p style={{ fontSize: '0.68rem', color: 'var(--text-secondary)', marginTop: '0.5rem', padding: '0 0.6rem' }}>
          ℹ️ No reference image — PSNR & SSIM unavailable for this image.
        </p>
      )}
    </div>
  );
}

// ── Pipeline summary bar ──────────────────────────────────────────────────────
function PipelineSummary({ pipeline }) {
  const active = pipeline.filter(s => s.name !== 'None');
  if (!active.length) return null;
  return (
    <div style={{
      marginTop: '0.75rem', padding: '0.55rem 0.75rem',
      background: 'rgba(0,242,254,0.05)',
      borderRadius: 8, border: '1px solid rgba(0,242,254,0.12)',
    }}>
      <p style={{ fontSize: '0.67rem', color: 'var(--text-secondary)', marginBottom: '0.3rem', fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase' }}>
        Active Pipeline
      </p>
      <div style={{ display: 'flex', alignItems: 'center', gap: '0.3rem', flexWrap: 'wrap' }}>
        {active.map((s, i) => (
          <React.Fragment key={i}>
            <span style={{
              fontSize: '0.72rem', fontWeight: 600,
              color: SLOT_COLORS[s.name] || 'var(--accent-cyan)',
              background: `${SLOT_COLORS[s.name]}15`,
              border: `1px solid ${SLOT_COLORS[s.name]}30`,
              borderRadius: 5, padding: '0.15rem 0.45rem',
            }}>{s.name}</span>
            {i < active.length - 1 && <ArrowRight size={11} color="var(--text-secondary)" />}
          </React.Fragment>
        ))}
      </div>
    </div>
  );
}

// ── Main Page ─────────────────────────────────────────────────────────────────
// Tezdeki "Ours" konfigürasyonu: GWA → CLAHE → BF → DCP.
// DCP omega=0.95, t0=0.10 — tezdeki figürün KULLANDIĞI değerler (pipeline sırası "DCP",
// bundle "UDCP" anahtarı eşleşmediği için DCP varsayılanlarıyla çalışır). Bu sayede arayüz
// tezdeki figür/tablo değerleriyle BİREBİR aynı (770→PSNR 25.90, UCIQE 0.499).
const THESIS_C111 = [
  { name: 'Gray World',          params: {} },
  { name: 'CLAHE',               params: { clip_limit: 1.0, tile_grid_size: [8, 8] } },
  { name: 'Bilateral Filter',    params: { d: 5, sigma_color: 25, sigma_space: 25 } },
  { name: 'DCP + Guided Filter', params: { patch_size: 15, omega: 0.95, t0: 0.10 } },
];

export default function PipelineMode() {
  const [pipeline, setPipeline] = useState(() =>
    THESIS_C111.map(s => ({ name: s.name, params: { ...s.params } }))
  );

  const [activeDs, setActiveDs]       = useState('EUVP');
  const [counts, setCounts]           = useState({});
  const [dsImages, setDsImages]       = useState([]);
  const [dsTotal, setDsTotal]         = useState(0);
  const [dsLoading, setDsLoading]     = useState(false);
  const [dsLoadingMore, setDsLoadMore]= useState(false);
  const [search, setSearch]           = useState('');
  const searchTimerRef                = useRef(null);
  const [selected, setSelected]       = useState(null);

  const [running, setRunning]         = useState(false);
  const [elapsed, setElapsed]         = useState(null);
  const [result, setResult]           = useState(null);

  const [dlStatus, setDlStatus]       = useState({});
  const [dlInfoOpen, setDlInfoOpen]   = useState(null);

  // Fetch dataset counts once
  useEffect(() => {
    fetch(`${API}/dataset/counts`)
      .then(r => r.ok ? r.json() : {})
      .then(setCounts)
      .catch(() => {});
  }, []);

  // Fetch DL model status
  const fetchDlStatus = useCallback(() => {
    fetch(`${API}/ai-models/status`)
      .then(r => r.ok ? r.json() : {})
      .then(setDlStatus)
      .catch(() => {});
  }, []);
  useEffect(() => { fetchDlStatus(); }, [fetchDlStatus]);

  // Core image fetch — always fetches from offset 0, appends=false
  const fetchImages = useCallback((ds, searchTerm) => {
    setDsLoading(true);
    setDsImages([]);
    setDsTotal(0);
    const params = new URLSearchParams({ dataset: ds, limit: PAGE_SIZE, offset: 0 });
    if (searchTerm) params.set('search', searchTerm);
    fetch(`${API}/dataset/images?${params}`)
      .then(r => r.ok ? r.json() : { results: [], total: 0 })
      .then(data => {
        setDsImages(data.results ?? []);
        setDsTotal(data.total ?? 0);
      })
      .catch(() => {})
      .finally(() => setDsLoading(false));
  }, []);

  // Load more (pagination)
  const handleLoadMore = useCallback(() => {
    setDsLoadMore(true);
    const params = new URLSearchParams({ dataset: activeDs, limit: PAGE_SIZE, offset: dsImages.length });
    if (search) params.set('search', search);
    fetch(`${API}/dataset/images?${params}`)
      .then(r => r.ok ? r.json() : { results: [] })
      .then(data => setDsImages(prev => [...prev, ...(data.results ?? [])]))
      .catch(() => {})
      .finally(() => setDsLoadMore(false));
  }, [activeDs, dsImages.length, search]);

  // Dataset değişince yeniden yükle
  useEffect(() => {
    fetchImages(activeDs, search);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeDs]);

  // Search debounce (400 ms) — sunucu tarafı arama
  const handleSearch = (val) => {
    setSearch(val);
    clearTimeout(searchTimerRef.current);
    searchTimerRef.current = setTimeout(() => {
      fetchImages(activeDs, val);
    }, 400);
  };

  const handleDsChange = (ds) => {
    setActiveDs(ds);
    setSearch('');
    setSelected(null);
    setResult(null);
    fetchImages(ds, '');
  };

  const handleRefresh = () => fetchImages(activeDs, search);

  // Pipeline'ı tezdeki C111'e sıfırla
  const resetToThesis = () =>
    setPipeline(THESIS_C111.map(s => ({ name: s.name, params: { ...s.params } })));

  // ── Sürükle-bırak: akıllı tanıma (ad + boyut eşleşmesi) ────────────────────
  const [dropState, setDropState] = useState(null); // null | 'over' | 'loading' | {error}
  const handleDropFile = useCallback(async (file) => {
    if (!file) return;
    setDropState('loading');
    try {
      const params = new URLSearchParams({ name: file.name, size: String(file.size) });
      const res = await fetch(`${API}/dataset/identify?${params}`);
      const data = await res.json();
      if (data.matched) {
        // Eşleşen görüntünün dataset sekmesine geç ve seç
        setActiveDs(data.dataset);
        setSelected({
          name: data.name, dataset: data.dataset, raw_path: data.raw_path,
          ref_path: data.ref_path, has_ref: data.has_ref, thumbnail: data.thumbnail,
        });
        setResult(null);
        setDropState(null);
      } else {
        setDropState({ error: data.reason || 'Görüntü datasette bulunamadı.' });
        setTimeout(() => setDropState(null), 6000);
      }
    } catch (e) {
      setDropState({ error: 'Tanıma başarısız: ' + e.message });
      setTimeout(() => setDropState(null), 6000);
    }
  }, []);

  // Run pipeline
  const handleRun = async () => {
    setRunning(true);
    const t0 = performance.now();
    try {
      const body = {
        image_path: selected?.raw_path ?? null,
        filters: pipeline.map(s => ({ name: s.name, params: s.params })),
        run_dl_models: true,
      };
      const res = await fetch(`${API}/run`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      if (res.ok) {
        const data = await res.json();
        setResult(data);
        setElapsed(Math.round(performance.now() - t0));
      }
    } catch (e) {
      console.error(e);
    } finally {
      setRunning(false);
    }
  };

  const updateSlot = (i, slot) => setPipeline(p => { const n = [...p]; n[i] = slot; return n; });

  const hasRef = result?.has_reference ?? null;
  const tableData = {
    original:   result?.metrics?.original ?? null,
    pipeline:   result?.metrics?.pipeline ?? null,
    'FunIE-GAN': result?.dl_models?.['FunIE-GAN']?.metrics ?? null,
    'Water-Net': result?.dl_models?.['Water-Net']?.metrics  ?? null,
    'U-Shape':   result?.dl_models?.['U-Shape']?.metrics ?? null,
  };

  return (
    <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.5rem' }}>

      {/* ── Header ── */}
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: '1rem' }}>
        <div>
          <h2 style={{ fontSize: '1.9rem', fontWeight: 700, marginBottom: '0.3rem' }}>
            Pipeline <span style={{ color: 'var(--accent-cyan)' }}>&amp;</span> Comparison
          </h2>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
            Build your filter pipeline · Compare with DL models · Score with PSNR / SSIM / UIQM / UCIQE
          </p>
        </div>
        <button className="btn-primary" onClick={handleRun} disabled={running}
          style={{ whiteSpace: 'nowrap', minWidth: 140 }}>
          {running
            ? <><Loader size={15} style={{ animation: 'spin 1s linear infinite' }} /> Processing…</>
            : <><Play size={15} fill="currentColor" /> Run Pipeline</>}
        </button>
      </div>

      {/* ── Main layout: Dataset | Results | Pipeline builder ── */}
      <div style={{ display: 'grid', gridTemplateColumns: '210px 1fr 270px', gap: '1.25rem', alignItems: 'start' }}>

        {/* ─── LEFT: Dataset browser ─── */}
        <div className="glass-panel" style={{ padding: '1rem', display: 'flex', flexDirection: 'column', minHeight: 520 }}>
          <DatasetBrowser
            images={dsImages}
            total={dsTotal}
            counts={counts}
            selectedPath={selected?.raw_path}
            onSelect={img => { setSelected(img); setResult(null); }}
            loading={dsLoading}
            loadingMore={dsLoadingMore}
            onRefresh={handleRefresh}
            onLoadMore={handleLoadMore}
            hasMore={dsImages.length < dsTotal}
            activeDs={activeDs}
            onDsChange={handleDsChange}
            search={search}
            onSearch={handleSearch}
            dropState={dropState}
            setDropState={setDropState}
            onDropFile={handleDropFile}
          />
        </div>

        {/* ─── CENTER: Results ─── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>

          {/* Original + Our Pipeline */}
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1rem' }}>
            <div className="glass-panel" style={{ padding: '1rem' }}>
              <ImagePane
                title="Original (Degraded)"
                src={result?.images?.original ?? selected?.thumbnail}
                metrics={result?.metrics?.original}
                accent="var(--text-secondary)"
                datasetBadge={selected?.dataset ?? null}
                hasRef={selected?.has_ref ?? null}
              />
            </div>
            <div className="glass-panel" style={{
              padding: '1rem',
              border: '1px solid rgba(0,242,254,0.25)',
              boxShadow: result ? '0 0 24px rgba(0,242,254,0.08)' : 'none',
              transition: 'box-shadow 0.4s',
            }}>
              <ImagePane
                title="Our Pipeline Output"
                src={result?.images?.pipeline}
                metrics={result?.metrics?.pipeline}
                accent="var(--accent-cyan)"
                datasetBadge={result ? (selected?.dataset ?? null) : null}
                hasRef={result?.has_reference ?? null}
                elapsed={result && elapsed}
              />
            </div>
          </div>

          {/* DL Models row */}
          <div>
            <h3 style={{ fontSize: '0.9rem', fontWeight: 600, marginBottom: '0.75rem',
              display: 'flex', alignItems: 'center', gap: '0.5rem', color: 'var(--text-secondary)' }}>
              <Layers size={15} color="var(--accent-blue)" />
              Deep Learning Comparison
            </h3>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(3,1fr)', gap: '0.85rem' }}>
              {DL_MODELS.map(({ id, label, year, enabled, mode }) => {
                const info = dlStatus[id];
                const modelResult = result?.dl_models?.[id];
                const loaded = info?.loaded && enabled;
                const imgSrc = modelResult?.image_b64 ?? null;
                const mets   = modelResult?.metrics ?? null;
                const isOffline = mode === 'offline';
                // Water-Net: bu görüntü için hazır çıktı yok mu?
                const noPrecomp = isOffline && result && !imgSrc;

                return (
                  <div key={id} className="glass-panel" style={{
                    padding: '0.85rem',
                    borderColor: !enabled ? 'var(--glass-border)' : loaded ? 'rgba(79,172,254,0.2)' : 'rgba(255,200,0,0.15)',
                    opacity: !enabled ? 0.55 : 1,
                    position: 'relative', overflow: 'hidden',
                  }}>
                    {/* Model header */}
                    <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.6rem' }}>
                      <div>
                        <span style={{ fontSize: '0.82rem', fontWeight: 700, color: enabled ? 'var(--accent-blue)' : 'var(--text-secondary)' }}>
                          {label}
                        </span>
                        <span style={{ fontSize: '0.6rem', color: 'var(--text-secondary)', marginLeft: 5 }}>{year}</span>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                        {!enabled && (
                          <span style={{ fontSize: '0.58rem', padding: '0.1rem 0.4rem', background: 'rgba(255,255,255,0.07)', borderRadius: 4, color: 'var(--text-secondary)' }}>
                            soon
                          </span>
                        )}
                        {enabled && isOffline && (
                          <span title="Tezdeki hazır çıktılar diskten sunulur (canlı TF yok)"
                            style={{ fontSize: '0.58rem', padding: '0.1rem 0.4rem',
                              background: 'rgba(167,139,250,0.15)', borderRadius: 4,
                              color: '#a78bfa', fontWeight: 600 }}>
                            offline
                          </span>
                        )}
                        {enabled && (
                          <button onClick={() => setDlInfoOpen(dlInfoOpen === id ? null : id)}
                            style={{ background: 'none', border: 'none', cursor: 'pointer',
                              color: 'var(--text-secondary)', padding: 0 }}>
                            <Info size={13} />
                          </button>
                        )}
                      </div>
                    </div>

                    <ImagePane
                      title=""
                      src={imgSrc}
                      metrics={mets}
                      accent="var(--accent-blue)"
                      disabled={!enabled}
                    />

                    {/* Status / install hint */}
                    {enabled && !loaded && !isOffline && (
                      <div style={{
                        marginTop: '0.5rem', padding: '0.4rem 0.55rem',
                        background: 'rgba(255,200,0,0.06)', borderRadius: 6,
                        border: '1px solid rgba(255,200,0,0.15)',
                      }}>
                        <p style={{ fontSize: '0.68rem', color: '#f0c040', marginBottom: dlInfoOpen === id ? '0.35rem' : 0 }}>
                          ⚠ Model not loaded
                        </p>
                        {dlInfoOpen === id && (
                          <>
                            <code style={{ fontSize: '0.6rem', color: 'var(--accent-cyan)', wordBreak: 'break-all', display: 'block', marginBottom: '0.3rem' }}>
                              {info?.install_hint}
                            </code>
                            {info?.weights_url && (
                              <a href={info.weights_url} target="_blank" rel="noreferrer"
                                style={{ fontSize: '0.63rem', color: 'var(--accent-blue)', display: 'flex', alignItems: 'center', gap: 3 }}>
                                <Download size={10} /> Download weights
                              </a>
                            )}
                          </>
                        )}
                      </div>
                    )}

                    {/* Water-Net offline: bu görüntü için hazır çıktı yok */}
                    {noPrecomp && (
                      <div style={{
                        marginTop: '0.5rem', padding: '0.4rem 0.55rem',
                        background: 'rgba(167,139,250,0.07)', borderRadius: 6,
                        border: '1px solid rgba(167,139,250,0.18)',
                      }}>
                        <p style={{ fontSize: '0.66rem', color: '#a78bfa', lineHeight: 1.45 }}>
                          Bu görüntü için hazır Water-Net çıktısı yok.
                          {dlInfoOpen === id && (
                            <span style={{ display: 'block', color: 'var(--text-secondary)', marginTop: '0.3rem' }}>
                              Kapsam: UIEB raw (890) + EUVP underwater_imagenet (3700).
                              Diğer görüntüler için offline inference gerekir.
                            </span>
                          )}
                        </p>
                      </div>
                    )}

                    {/* Offline hazır + henüz çalıştırılmadı */}
                    {enabled && isOffline && loaded && !result && !running && (
                      <p style={{ fontSize: '0.66rem', color: '#a78bfa', marginTop: '0.5rem', display: 'flex', alignItems: 'center', gap: 4 }}>
                        <Database size={11} /> Hazır çıktı mevcut — Run Pipeline'a basın
                      </p>
                    )}

                    {/* Canlı model hazır + henüz çalıştırılmadı */}
                    {enabled && !isOffline && loaded && !imgSrc && !running && (
                      <p style={{ fontSize: '0.68rem', color: 'var(--accent-green)', marginTop: '0.5rem', display: 'flex', alignItems: 'center', gap: 4 }}>
                        <CheckCircle2 size={12} /> Ready — click Run Pipeline
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          {/* Metrics comparison table */}
          <div className="glass-panel" style={{ padding: '1rem' }}>
            <h3 style={{ fontSize: '0.9rem', fontWeight: 600, marginBottom: '0.85rem',
              display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <BarChart2 size={15} color="var(--accent-green)" />
              Metrics Comparison
              {result && selected?.dataset && <DatasetBadge dataset={selected.dataset} />}
            </h3>
            <MetricsTable data={tableData} hasRef={hasRef} />
          </div>
        </div>

        {/* ─── RIGHT: Pipeline builder + selected info ─── */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>

          {/* Filter pipeline builder */}
          <div className="glass-panel" style={{ padding: '1rem' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem', marginBottom: '0.6rem' }}>
              <SlidersHorizontal size={15} color="var(--accent-cyan)" />
              <h3 style={{ fontSize: '0.9rem', fontWeight: 600, flex: 1 }}>Filter Pipeline</h3>
              <button onClick={resetToThesis} title="Tezdeki en iyi (Ours) konfigürasyonuna sıfırla"
                style={{
                  display: 'flex', alignItems: 'center', gap: 4,
                  fontSize: '0.62rem', fontWeight: 600, cursor: 'pointer',
                  padding: '0.22rem 0.5rem', borderRadius: 6,
                  border: '1px solid rgba(0,242,254,0.3)', background: 'rgba(0,242,254,0.08)',
                  color: 'var(--accent-cyan)',
                }}>
                <RotateCcw size={11} /> Tez Ayarı
              </button>
            </div>
            <p style={{ fontSize: '0.7rem', color: 'var(--text-secondary)', marginBottom: '0.85rem', lineHeight: 1.5 }}>
              Varsayılan = tezdeki <strong style={{ color: 'var(--accent-cyan)' }}>en iyi pipeline</strong> (GWA→CLAHE→BF→DCP).
              Sıralama önemlidir (4! = 24 permütasyon).
            </p>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '0.45rem' }}>
              {pipeline.map((slot, i) => (
                <FilterSlot key={i} index={i} slot={slot}
                  onChange={s => updateSlot(i, s)} />
              ))}
            </div>

            <PipelineSummary pipeline={pipeline} />
          </div>

          {/* Selected image card */}
          {selected && (
            <div className="glass-panel" style={{ padding: '1rem' }}>
              <h4 style={{ fontSize: '0.82rem', fontWeight: 600, marginBottom: '0.6rem', color: 'var(--text-secondary)' }}>
                Selected Image
              </h4>
              <img src={selected.thumbnail} alt={selected.name}
                style={{ width: '100%', borderRadius: 7, marginBottom: '0.6rem', display: 'block' }} />

              <div style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>File</span>
                  <span style={{ fontSize: '0.7rem', color: 'var(--text-primary)', maxWidth: '65%',
                    overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap', textAlign: 'right' }}>
                    {selected.name}
                  </span>
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>Dataset</span>
                  <DatasetBadge dataset={selected.dataset} />
                </div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontSize: '0.7rem', color: 'var(--text-secondary)' }}>Reference</span>
                  <span style={{ fontSize: '0.7rem', fontWeight: 600,
                    color: selected.has_ref ? 'var(--accent-green)' : '#ff6b6b' }}>
                    {selected.has_ref ? '✓ Available' : '✗ Not found'}
                  </span>
                </div>
              </div>
            </div>
          )}

          {/* Quick tips */}
          {!selected && (
            <div style={{
              padding: '1rem', borderRadius: 12, textAlign: 'center',
              border: '1px dashed var(--glass-border)', color: 'var(--text-secondary)',
            }}>
              <Database size={24} style={{ opacity: 0.2, margin: '0 auto 0.5rem', display: 'block' }} />
              <p style={{ fontSize: '0.75rem' }}>Select an image from the dataset browser to begin</p>
            </div>
          )}
        </div>

      </div>

      <style>{`@keyframes spin { to { transform: rotate(360deg); } }`}</style>
    </div>
  );
}
