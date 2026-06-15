import React, { useState, useEffect, useRef, useCallback } from 'react';
import {
  Wifi, WifiOff, Terminal, Video, RefreshCw, Settings,
  ChevronRight, Cpu, Zap, Camera, Radio, MonitorPlay,
  AlertCircle, CheckCircle2, X, ArrowRight
} from 'lucide-react';
import SSHTerminal from '../components/SSHTerminal';

// ── Quick command presets ─────────────────────────────────────────────────────
const QUICK_CMDS = {
  jetson: [
    { label: 'Camera List',  cmd: 'ls /dev/video*' },
    { label: 'GPU Usage',    cmd: 'nvidia-smi' },
    { label: 'CPU Temp',     cmd: 'cat /sys/class/thermal/thermal_zone0/temp' },
    { label: 'Disk Space',   cmd: 'df -h /' },
    { label: 'System Info',  cmd: 'uname -a' },
    { label: 'Camera Status',cmd: 'sudo systemctl status nvargus-daemon' },
    { label: 'Free Memory',  cmd: 'free -h' },
    { label: 'IP Address',   cmd: 'hostname -I' },
  ],
  raspberrypi: [
    { label: 'CPU Temp',   cmd: 'vcgencmd measure_temp' },
    { label: 'IP Address', cmd: 'hostname -I' },
    { label: 'CPU Usage',  cmd: 'top -bn1 | head -5' },
    { label: 'Disk Space', cmd: 'df -h /' },
    { label: 'Network',    cmd: 'ip addr show' },
    { label: 'System Info',cmd: 'uname -a' },
    { label: 'Free Memory',cmd: 'free -h' },
    { label: 'Uptime',     cmd: 'uptime' },
  ],
};

// ── Config Edit Modal ─────────────────────────────────────────────────────────
function ConfigModal({ device, config, onSave, onClose }) {
  const [form, setForm] = useState({
    host: config?.host || '',
    port: config?.port || 22,
    username: config?.username || '',
    password: config?.password || '',
  });

  const handleSave = async () => {
    try {
      const res = await fetch(`http://localhost:8000/api/hardware/config/${device}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(form),
      });
      if (res.ok) { onSave(); onClose(); }
    } catch (e) {
      console.error('Config save error', e);
    }
  };

  return (
    <div style={{
      position: 'fixed', inset: 0, background: 'rgba(0,0,0,0.7)',
      backdropFilter: 'blur(4px)', display: 'flex', alignItems: 'center',
      justifyContent: 'center', zIndex: 1000,
    }}>
      <div className="glass-panel" style={{ width: 380, padding: '2rem' }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '1.5rem' }}>
          <h3 style={{ fontSize: '1.1rem', fontWeight: 600 }}>Configure {device}</h3>
          <button onClick={onClose} className="btn-glass" style={{ padding: '0.3rem 0.6rem' }}>
            <X size={16} />
          </button>
        </div>
        {[
          { key: 'host', label: 'IP Address', type: 'text', placeholder: '192.168.1.101' },
          { key: 'port', label: 'Port', type: 'number', placeholder: '22' },
          { key: 'username', label: 'Username', type: 'text', placeholder: 'ahmet' },
          { key: 'password', label: 'Password', type: 'password', placeholder: '(leave blank for key auth)' },
        ].map(({ key, label, type, placeholder }) => (
          <div key={key} style={{ marginBottom: '1rem' }}>
            <label style={{ display: 'block', fontSize: '0.8rem', color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
              {label}
            </label>
            <input
              type={type}
              value={form[key]}
              onChange={e => setForm(f => ({ ...f, [key]: e.target.value }))}
              placeholder={placeholder}
              style={{
                width: '100%', padding: '0.6rem 0.8rem',
                background: 'rgba(0,0,0,0.4)', color: 'var(--text-primary)',
                border: '1px solid var(--glass-border)', borderRadius: 8,
                outline: 'none', fontFamily: 'inherit', fontSize: '0.9rem',
              }}
            />
          </div>
        ))}
        <div style={{ display: 'flex', gap: '0.75rem', marginTop: '1.5rem' }}>
          <button className="btn-primary" onClick={handleSave} style={{ flex: 1 }}>Save</button>
          <button className="btn-glass" onClick={onClose} style={{ flex: 1 }}>Cancel</button>
        </div>
        <p style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', marginTop: '1rem' }}>
          For key-based auth, leave password blank and ensure your public key is on the device.
        </p>
      </div>
    </div>
  );
}

// ── Device Status Card ────────────────────────────────────────────────────────
function DeviceCard({ deviceKey, info, onConnectSSH, onConfig }) {
  const online = info?.status === 'online';
  const accentColor = deviceKey === 'jetson' ? 'var(--accent-cyan)' : 'var(--accent-blue)';
  const iconBg = online ? 'rgba(0,242,96,0.12)' : 'rgba(255,8,68,0.1)';
  const Icon = deviceKey === 'jetson' ? Cpu : Radio;

  return (
    <div className="glass-panel" style={{
      borderColor: online ? 'rgba(0,242,96,0.2)' : 'var(--glass-border)',
      transition: 'border-color 0.5s',
    }}>
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: '1rem' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '1rem', flex: 1 }}>
          <div style={{ padding: '0.75rem', background: iconBg, borderRadius: 12, flexShrink: 0 }}>
            <Icon size={22} color={online ? 'var(--accent-green)' : 'var(--accent-red)'} />
          </div>
          <div style={{ flex: 1, minWidth: 0 }}>
            <h3 style={{ fontSize: '1rem', fontWeight: 600, marginBottom: '0.2rem' }}>
              {info?.label || deviceKey}
            </h3>
            <p style={{ fontSize: '0.78rem', color: 'var(--text-secondary)', marginBottom: '0.4rem' }}>
              {info?.description}
            </p>
            <code style={{ fontSize: '0.75rem', color: accentColor, opacity: 0.85 }}>
              {info?.host}
            </code>
          </div>
        </div>
        <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end', gap: '0.5rem', flexShrink: 0 }}>
          {online ? (
            <>
              <span className="badge online animate-pulse">Online</span>
              <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>
                {info.ping_ms != null ? `${info.ping_ms} ms` : 'Ping OK'}
              </span>
            </>
          ) : (
            <span className="badge offline">Offline</span>
          )}
        </div>
      </div>

      <div style={{ display: 'flex', gap: '0.6rem', marginTop: '1.2rem', flexWrap: 'wrap' }}>
        <button
          className="btn-primary"
          onClick={() => onConnectSSH(deviceKey)}
          style={{ fontSize: '0.82rem', padding: '0.5rem 0.9rem', flex: 1, minWidth: 120 }}
        >
          <Terminal size={15} />
          SSH Connect
        </button>
        <button
          className="btn-glass"
          onClick={() => onConfig(deviceKey)}
          style={{ fontSize: '0.82rem', padding: '0.5rem 0.7rem' }}
        >
          <Settings size={15} />
        </button>
      </div>

      {deviceKey === 'jetson' && info?.cameras > 0 && (
        <div style={{
          marginTop: '0.8rem', padding: '0.4rem 0.8rem',
          background: 'rgba(0,242,254,0.06)', borderRadius: 8,
          fontSize: '0.75rem', color: 'var(--accent-cyan)',
          display: 'flex', alignItems: 'center', gap: '0.4rem',
        }}>
          <Camera size={13} />
          {info.cameras} camera slot{info.cameras > 1 ? 's' : ''} available
        </div>
      )}
    </div>
  );
}

// ── Camera Feed Placeholder ───────────────────────────────────────────────────
function CameraFeed({ label, streamUrl, online }) {
  return (
    <div className="glass-panel" style={{ padding: '0.75rem', position: 'relative', overflow: 'hidden' }}>
      {/* Top-left label */}
      <div style={{
        position: 'absolute', top: '1.2rem', left: '1.2rem', zIndex: 10,
        background: 'rgba(0,0,0,0.65)', padding: '0.25rem 0.6rem',
        borderRadius: 6, backdropFilter: 'blur(4px)',
      }}>
        <span style={{ color: 'var(--accent-cyan)', fontSize: '0.75rem', fontWeight: 700 }}>{label}</span>
      </div>

      {/* Top-right metrics */}
      {online && (
        <div style={{
          position: 'absolute', top: '1.2rem', right: '1.2rem', zIndex: 10,
          background: 'rgba(0,0,0,0.65)', padding: '0.25rem 0.6rem',
          borderRadius: 6, backdropFilter: 'blur(4px)',
          display: 'flex', gap: '0.75rem',
        }}>
          <span style={{ color: 'var(--accent-green)', fontSize: '0.75rem', fontWeight: 700 }}>-- FPS</span>
          <span style={{ color: 'var(--text-primary)', fontSize: '0.75rem' }}>PSNR --</span>
          <span style={{ color: 'var(--text-primary)', fontSize: '0.75rem' }}>SSIM --</span>
        </div>
      )}

      {/* Stream */}
      <div style={{
        width: '100%', aspectRatio: '16/9', background: '#07090f',
        borderRadius: 8, overflow: 'hidden',
        display: 'flex', alignItems: 'center', justifyContent: 'center',
        border: '1px solid var(--glass-border)',
      }}>
        {streamUrl && online ? (
          <img
            src={streamUrl}
            alt={label}
            style={{ width: '100%', height: '100%', objectFit: 'cover' }}
          />
        ) : (
          <div style={{ textAlign: 'center', color: 'var(--text-secondary)', padding: '2rem' }}>
            <Video size={40} style={{ opacity: 0.15, marginBottom: '0.75rem', display: 'block', margin: '0 auto 0.75rem' }} />
            <p style={{ fontSize: '0.85rem' }}>
              {online ? 'Connecting to stream...' : 'No signal — device offline'}
            </p>
            {online && (
              <p style={{ fontSize: '0.75rem', marginTop: '0.4rem', opacity: 0.6 }}>
                Start GStreamer / RTSP on Jetson Nano
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

// ── Raw + Enhanced feed pair ────────────────────────────────────────────────
function RawEnhancedFeed({ label, source, rawUrl, procUrl, fps, uiqm, uciqe, live }) {
  const Box = ({ tag, tagColor, url }) => (
    <div style={{ flex: 1, minWidth: 0 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 5, marginBottom: 4 }}>
        <span style={{
          fontSize: '0.62rem', fontWeight: 700, letterSpacing: '0.04em',
          color: tagColor, background: `${tagColor}18`, border: `1px solid ${tagColor}30`,
          borderRadius: 4, padding: '0.1rem 0.4rem',
        }}>{tag}</span>
      </div>
      <div style={{
        width: '100%', aspectRatio: '4/3', background: '#07090f',
        borderRadius: 8, overflow: 'hidden', border: `1px solid ${tagColor}30`,
        display: 'flex', alignItems: 'center', justifyContent: 'center',
      }}>
        {live && url ? (
          <img src={url} alt={tag} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
        ) : (
          <Video size={24} style={{ opacity: 0.15 }} />
        )}
      </div>
    </div>
  );

  return (
    <div className="glass-panel" style={{ padding: '0.85rem' }}>
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '0.6rem' }}>
        <span style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--accent-cyan)', display: 'flex', alignItems: 'center', gap: 6 }}>
          <Camera size={14} /> {label}
          {source && <span style={{ fontSize: '0.62rem', color: 'var(--text-secondary)', fontWeight: 400 }}>({source})</span>}
        </span>
        <div style={{ display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
          {uiqm != null && (
            <span style={{ fontSize: '0.66rem', color: 'var(--accent-cyan)' }}>UIQM {uiqm}</span>
          )}
          {uciqe != null && (
            <span style={{ fontSize: '0.66rem', color: 'var(--accent-green)' }}>UCIQE {uciqe}</span>
          )}
          {live
            ? <span style={{ fontSize: '0.66rem', color: 'var(--accent-green)' }}>{fps ?? 0} FPS</span>
            : <span style={{ fontSize: '0.64rem', color: 'var(--text-secondary)' }}>offline</span>}
        </div>
      </div>
      <div style={{ display: 'flex', gap: '0.7rem', alignItems: 'center' }}>
        <Box tag="RAW" tagColor="var(--text-secondary)" url={rawUrl} />
        <ArrowRight size={16} color="var(--accent-cyan)" style={{ flexShrink: 0, opacity: 0.6 }} />
        <Box tag="ENHANCED" tagColor="var(--accent-cyan)" url={procUrl} />
      </div>
    </div>
  );
}

// ── Edge Pipeline Section (Pi → Jetson → C111) ──────────────────────────────
function EdgePipelineSection({ pipeline }) {
  const [showSample, setShowSample] = useState(false);  // 'Örnek Video' tuşu
  const reachable = pipeline?.reachable;
  const obs = pipeline?.observer_url;
  const data = pipeline?.data;
  const rpi = data?.rpi_link;
  const cams = data?.cameras || {};
  const sample = data?.sample;
  const sampleAvail = !!sample?.available;
  const rpiSending = !!rpi?.connected;
  const piRealCam = rpiSending && rpi?.source && rpi.source !== 'blank-source';

  // Aktif kamera akışlarını topla (kamera nereye takılıysa otomatik görünür)
  const feeds = [];
  if (piRealCam) {
    feeds.push({
      key: 'pi', label: 'Pi Kamerası', source: rpi.source,
      rawUrl: `${obs}/rpi.mjpg`, procUrl: `${obs}/rpi_proc.mjpg`,
      fps: rpi.fps, uiqm: rpi.uiqm, uciqe: rpi.uciqe, live: true,
    });
  }
  ['0', '1'].forEach(cid => {
    const c = cams[cid];
    if (c?.opened) {
      feeds.push({
        key: `cam${cid}`, label: `Jetson CAM ${cid}`, source: 'CSI',
        rawUrl: `${obs}/cam${cid}_raw.mjpg`, procUrl: `${obs}/cam${cid}_proc.mjpg`,
        fps: c.fps, uiqm: c.uiqm, uciqe: c.uciqe, live: true,
      });
    }
  });

  return (
    <div>
      <h3 style={{
        fontSize: '1.1rem', fontWeight: 500, marginBottom: '1rem',
        display: 'flex', alignItems: 'center', gap: '0.5rem',
      }}>
        <MonitorPlay size={18} color="var(--accent-cyan)" />
        Edge İşleme Hattı
        <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)', fontWeight: 400 }}>
          — kamera otomatik algılanır · Raw → Enhanced
        </span>
        <span style={{ marginLeft: 'auto', display: 'flex', alignItems: 'center', gap: '0.6rem' }}>
          {reachable && sampleAvail && (
            <button onClick={() => setShowSample(v => !v)}
              title="Örnek su altı videosunu oynat / canlı kameraya dön"
              style={{
                display: 'flex', alignItems: 'center', gap: 5, cursor: 'pointer',
                fontSize: '0.7rem', fontWeight: 600, padding: '0.3rem 0.7rem', borderRadius: 7,
                border: `1px solid ${showSample ? 'var(--accent-cyan)' : 'var(--glass-border)'}`,
                background: showSample ? 'rgba(0,242,254,0.12)' : 'rgba(255,255,255,0.04)',
                color: showSample ? 'var(--accent-cyan)' : 'var(--text-primary)',
              }}>
              {showSample
                ? <><Camera size={13} /> Canlı Kamera</>
                : <><Video size={13} /> Örnek Video</>}
            </button>
          )}
          {reachable ? (
            <span className="badge online" style={{ fontSize: '0.65rem' }}>
              jetson_processor çalışıyor{data?.uptime_s != null ? ` · ${Math.round(data.uptime_s)}s` : ''}
            </span>
          ) : (
            <span className="badge offline" style={{ fontSize: '0.65rem' }}>Jetson işleyici offline</span>
          )}
        </span>
      </h3>

      {!reachable && (
        <div style={{
          padding: '0.85rem 1rem', background: 'rgba(255,200,0,0.06)',
          border: '1px solid rgba(255,200,0,0.18)', borderRadius: 10,
          fontSize: '0.8rem', color: 'var(--text-secondary)', marginBottom: '1rem',
        }}>
          <AlertCircle size={14} color="#f0c040" style={{ verticalAlign: 'middle', marginRight: 6 }} />
          Jetson işleyici servisi yanıt vermiyor (servis durmuş veya cihaz kapalı).
          {pipeline?.error && (
            <span style={{ fontSize: '0.72rem', opacity: 0.7 }}> ({pipeline.error})</span>
          )}
        </div>
      )}

      {/* Pi → Jetson bağlantı durumu (kompakt şerit) */}
      <div className="glass-panel" style={{
        padding: '0.6rem 0.9rem', marginBottom: '1rem',
        display: 'flex', alignItems: 'center', gap: '0.7rem',
        borderColor: rpiSending ? 'rgba(0,242,96,0.25)' : 'var(--glass-border)',
      }}>
        <Radio size={16} color={rpiSending ? 'var(--accent-green)' : 'var(--text-secondary)'} />
        <span style={{ fontSize: '0.8rem', fontWeight: 600 }}>Raspberry Pi → Jetson</span>
        {rpiSending
          ? <span className="badge online" style={{ fontSize: '0.6rem' }}>Veri akıyor</span>
          : <span className="badge offline" style={{ fontSize: '0.6rem' }}>Bağlantı yok</span>}
        <span style={{ fontSize: '0.74rem', color: 'var(--text-secondary)' }}>
          {rpiSending
            ? <>kaynak: <strong style={{ color: 'var(--accent-blue)' }}>{rpi?.source}</strong> · {rpi?.fps ?? 0} FPS · {rpi?.frames ?? 0} kare
                {rpi?.source === 'blank-source' && <span style={{ color: '#f0c040' }}> (boş ekran — Pi'ye kamera tak)</span>}</>
            : 'Pi veri göndermiyor (rpi-streamer servisi?)'}
        </span>
      </div>

      {/* ÖRNEK VİDEO modu — 'Örnek Video' tuşuna basıldığında */}
      {showSample && sampleAvail ? (
        <RawEnhancedFeed
          label="Örnek Video" source={sample?.name || 'underwater.mp4'}
          rawUrl={`${obs}/sample.mjpg`} procUrl={`${obs}/sample_proc.mjpg`}
          fps={sample?.fps} uiqm={sample?.uiqm} uciqe={sample?.uciqe} live={reachable} />
      ) :
      /* CANLI KAMERA — RAW + ENHANCED (kamera nereye takılıysa otomatik) */
      feeds.length > 0 ? (
        <div style={{
          display: 'grid',
          gridTemplateColumns: feeds.length > 1 ? '1fr 1fr' : '1fr',
          gap: '1rem',
        }}>
          {feeds.map(f => (
            <RawEnhancedFeed key={f.key} label={f.label} source={f.source}
              rawUrl={f.rawUrl} procUrl={f.procUrl}
              fps={f.fps} uiqm={f.uiqm} uciqe={f.uciqe} live={reachable && f.live} />
          ))}
        </div>
      ) : reachable ? (
        <div style={{
          padding: '2rem', textAlign: 'center', color: 'var(--text-secondary)',
          border: '1px dashed var(--glass-border)', borderRadius: 12,
        }}>
          <Camera size={30} style={{ opacity: 0.2, margin: '0 auto 0.6rem', display: 'block' }} />
          <p style={{ fontSize: '0.82rem' }}>Aktif kamera yok.</p>
          <p style={{ fontSize: '0.72rem', marginTop: 4 }}>
            Kamerayı Pi'ye veya Jetson'a tak — sistem otomatik algılar. Ya da yukarıdan
            <strong style={{ color: 'var(--accent-cyan)' }}> Örnek Video</strong>'ya bas.
          </p>
        </div>
      ) : null}
    </div>
  );
}

// ── Main ──────────────────────────────────────────────────────────────────────
export default function HardwareMode() {
  const [status, setStatus] = useState({});
  const [config, setConfig] = useState({});
  const [pipeline, setPipeline] = useState(null);   // Jetson observer /status proxy
  const [activeTermDevice, setActiveTermDevice] = useState('jetson');
  const [termVisible, setTermVisible] = useState(false);
  const [configModal, setConfigModal] = useState(null); // 'jetson' | 'raspberrypi' | null
  const [connStatus, setConnStatus] = useState({});    // {jetson: 'connected'|'disconnected'}

  const termRefs = { jetson: useRef(null), raspberrypi: useRef(null) };

  const fetchStatus = useCallback(async () => {
    try {
      const [statusRes, configRes, pipeRes] = await Promise.all([
        fetch('http://localhost:8000/api/hardware/status'),
        fetch('http://localhost:8000/api/hardware/config'),
        fetch('http://localhost:8000/api/hardware/pipeline-status'),
      ]);
      if (statusRes.ok) setStatus(await statusRes.json());
      if (configRes.ok) setConfig(await configRes.json());
      if (pipeRes.ok)   setPipeline(await pipeRes.json());
    } catch {}
  }, []);

  useEffect(() => {
    fetchStatus();
    const t = setInterval(fetchStatus, 4000);
    return () => clearInterval(t);
  }, [fetchStatus]);

  const handleConnectSSH = (device) => {
    setActiveTermDevice(device);
    setTermVisible(true);
    setTimeout(() => termRefs[device]?.current?.reconnect(), 150);
  };

  const sendQuickCmd = (cmd) => {
    termRefs[activeTermDevice]?.current?.sendCommand(cmd);
  };

  const jetsonOnline = status?.jetson?.status === 'online';
  const rpiOnline    = status?.raspberrypi?.status === 'online';

  return (
    <div className="fade-in" style={{ display: 'flex', flexDirection: 'column', gap: '1.75rem' }}>

      {/* Header */}
      <div>
        <h2 style={{ fontSize: '1.9rem', fontWeight: 600, marginBottom: '0.4rem' }}>Hardware & Streams</h2>
        <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
          Monitor Jetson Nano &amp; Raspberry Pi, manage SSH sessions, and view live camera feeds.
        </p>
      </div>

      {/* Device Status Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '1.25rem' }}>
        {['jetson', 'raspberrypi'].map(key => (
          <DeviceCard
            key={key}
            deviceKey={key}
            info={status[key]}
            onConnectSSH={handleConnectSSH}
            onConfig={setConfigModal}
          />
        ))}
      </div>

      {/* Refresh + global action bar */}
      <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center' }}>
        <button className="btn-glass" onClick={fetchStatus} style={{ fontSize: '0.85rem' }}>
          <RefreshCw size={15} />
          Refresh Status
        </button>
        <div style={{ flex: 1, height: 1, background: 'var(--glass-border)' }} />
        <span style={{ fontSize: '0.75rem', color: 'var(--text-secondary)' }}>Auto-refresh every 6s</span>
      </div>

      {/* SSH Terminal Section */}
      <div className="glass-panel" style={{ padding: 0, overflow: 'hidden' }}>
        {/* Terminal header + tabs */}
        <div style={{
          display: 'flex', alignItems: 'center', justifyContent: 'space-between',
          padding: '0.6rem 1rem',
          background: 'rgba(0,0,0,0.35)', borderBottom: '1px solid var(--glass-border)',
        }}>
          <div style={{ display: 'flex', gap: '0.5rem', alignItems: 'center' }}>
            <Terminal size={16} color="var(--accent-cyan)" />
            <span style={{ fontSize: '0.85rem', fontWeight: 600, color: 'var(--accent-cyan)' }}>SSH Terminal</span>
            {/* Tabs */}
            {['jetson', 'raspberrypi'].map(dev => (
              <button
                key={dev}
                onClick={() => { setActiveTermDevice(dev); setTermVisible(true); }}
                style={{
                  marginLeft: '0.5rem',
                  padding: '0.25rem 0.75rem',
                  borderRadius: 6,
                  border: `1px solid ${activeTermDevice === dev && termVisible ? 'var(--accent-cyan)' : 'var(--glass-border)'}`,
                  background: activeTermDevice === dev && termVisible ? 'rgba(0,242,254,0.08)' : 'transparent',
                  color: activeTermDevice === dev && termVisible ? 'var(--accent-cyan)' : 'var(--text-secondary)',
                  cursor: 'pointer', fontSize: '0.8rem', fontFamily: 'inherit',
                  transition: 'all 0.2s',
                  display: 'flex', alignItems: 'center', gap: '0.35rem',
                }}
              >
                <span style={{
                  width: 7, height: 7, borderRadius: '50%',
                  background: (dev === 'jetson' ? jetsonOnline : rpiOnline) ? 'var(--accent-green)' : 'var(--accent-red)',
                  display: 'inline-block',
                }} />
                {dev === 'jetson' ? 'Jetson' : 'RPi'}
              </button>
            ))}
          </div>
          {/* macOS-style window buttons */}
          <div style={{ display: 'flex', gap: '0.4rem', alignItems: 'center' }}>
            {termVisible && (
              <button
                className="btn-glass"
                onClick={() => termRefs[activeTermDevice]?.current?.reconnect()}
                style={{ padding: '0.25rem 0.6rem', fontSize: '0.75rem' }}
              >
                <RefreshCw size={12} />
              </button>
            )}
            <button
              onClick={() => setTermVisible(v => !v)}
              className="btn-glass"
              style={{ padding: '0.25rem 0.6rem', fontSize: '0.75rem' }}
            >
              {termVisible ? 'Collapse' : 'Expand'}
            </button>
          </div>
        </div>

        {/* xterm terminal */}
        {termVisible && (
          <>
            <div style={{
              background: '#050810', padding: '0.5rem 0.75rem',
              height: '300px', overflow: 'hidden', position: 'relative',
            }}>
              {['jetson', 'raspberrypi'].map(dev => (
                <div key={dev} style={{ display: activeTermDevice === dev ? 'block' : 'none', height: '100%' }}>
                  <SSHTerminal
                    ref={termRefs[dev]}
                    device={dev}
                    onConnected={() => setConnStatus(s => ({ ...s, [dev]: 'connected' }))}
                    onDisconnected={() => setConnStatus(s => ({ ...s, [dev]: 'disconnected' }))}
                  />
                </div>
              ))}
            </div>

            {/* Quick Commands */}
            <div style={{
              padding: '0.6rem 1rem',
              background: 'rgba(0,0,0,0.25)',
              borderTop: '1px solid var(--glass-border)',
              display: 'flex', flexWrap: 'wrap', gap: '0.4rem', alignItems: 'center',
            }}>
              <span style={{ fontSize: '0.72rem', color: 'var(--text-secondary)', marginRight: '0.25rem' }}>
                Quick:
              </span>
              {(QUICK_CMDS[activeTermDevice] || []).map(({ label, cmd }) => (
                <button
                  key={label}
                  className="btn-glass"
                  onClick={() => sendQuickCmd(cmd)}
                  style={{ fontSize: '0.72rem', padding: '0.25rem 0.6rem', borderRadius: 6 }}
                >
                  <ChevronRight size={11} />
                  {label}
                </button>
              ))}
            </div>
          </>
        )}

        {!termVisible && (
          <div style={{
            padding: '0.75rem 1rem',
            display: 'flex', gap: '0.5rem', alignItems: 'center',
          }}>
            {['jetson', 'raspberrypi'].map(dev => (
              <button
                key={dev}
                className="btn-glass"
                onClick={() => handleConnectSSH(dev)}
                style={{ fontSize: '0.82rem' }}
              >
                <Terminal size={14} />
                Connect to {dev === 'jetson' ? 'Jetson' : 'RPi'}
              </button>
            ))}
          </div>
        )}
      </div>

      {/* ── Edge İşleme Hattı (Pi → Jetson → C111) ── */}
      <EdgePipelineSection pipeline={pipeline} />

      {/* Config Modal */}
      {configModal && (
        <ConfigModal
          device={configModal}
          config={config[configModal]}
          onSave={fetchStatus}
          onClose={() => setConfigModal(null)}
        />
      )}
    </div>
  );
}
