import { useEffect, useRef, forwardRef, useImperativeHandle } from 'react';
import { Terminal } from '@xterm/xterm';
import { FitAddon } from '@xterm/addon-fit';
import '@xterm/xterm/css/xterm.css';

const SSHTerminal = forwardRef(({ device, onConnected, onDisconnected }, ref) => {
  const containerRef = useRef(null);
  const termRef = useRef(null);
  const wsRef = useRef(null);
  const fitRef = useRef(null);

  useImperativeHandle(ref, () => ({
    sendCommand: (cmd) => {
      if (wsRef.current?.readyState === WebSocket.OPEN) {
        wsRef.current.send(cmd + '\n');
      }
    },
    reconnect: () => connect(),
    disconnect: () => wsRef.current?.close(),
  }));

  const connect = () => {
    if (wsRef.current && wsRef.current.readyState < 2) wsRef.current.close();

    const ws = new WebSocket(`ws://localhost:8000/api/hardware/ws/terminal/${device}`);
    wsRef.current = ws;

    const term = termRef.current;

    ws.onopen = () => {
      term.write('\x1b[0m');
      onConnected?.();
    };

    ws.onmessage = (e) => {
      term.write(typeof e.data === 'string' ? e.data : new Uint8Array(e.data));
    };

    ws.onclose = () => {
      term.write('\r\n\x1b[90m[Connection closed]\x1b[0m\r\n');
      onDisconnected?.();
    };

    ws.onerror = () => {
      term.write(`\r\n\x1b[31m[Could not connect to ${device}]\x1b[0m\r\n`);
      onDisconnected?.();
    };

    term.onData((data) => {
      if (ws.readyState === WebSocket.OPEN) ws.send(data);
    });
  };

  useEffect(() => {
    if (!containerRef.current) return;

    const term = new Terminal({
      cursorBlink: true,
      convertEol: true,
      scrollback: 2000,
      theme: {
        background: '#050810',
        foreground: '#c9d1d9',
        cursor: '#00f260',
        cursorAccent: '#000',
        selection: 'rgba(0,242,254,0.25)',
        black: '#0d1117', brightBlack: '#484f58',
        red: '#ff0844',   brightRed: '#ff4444',
        green: '#00f260', brightGreen: '#39d353',
        yellow: '#e3b341',brightYellow: '#f0d050',
        blue: '#4facfe',  brightBlue: '#79c0ff',
        magenta: '#a855f7',brightMagenta: '#d2a8ff',
        cyan: '#00f2fe',  brightCyan: '#56d3f7',
        white: '#8b949e', brightWhite: '#f0f6fc',
      },
      fontFamily: '"JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, monospace',
      fontSize: 13,
      lineHeight: 1.4,
      letterSpacing: 0.5,
    });

    const fit = new FitAddon();
    term.loadAddon(fit);
    term.open(containerRef.current);

    // Small delay so container has correct dimensions
    setTimeout(() => fit.fit(), 50);

    termRef.current = term;
    fitRef.current = fit;

    const ro = new ResizeObserver(() => {
      try {
        fit.fit();
        if (wsRef.current?.readyState === WebSocket.OPEN) {
          wsRef.current.send(JSON.stringify({ type: 'resize', cols: term.cols, rows: term.rows }));
        }
      } catch {}
    });
    ro.observe(containerRef.current);

    term.write(`\x1b[36mTerminal ready. Use the "Connect SSH" button to start a session.\x1b[0m\r\n`);

    return () => {
      ro.disconnect();
      wsRef.current?.close();
      term.dispose();
    };
  }, [device]);

  return (
    <div
      ref={containerRef}
      style={{ width: '100%', height: '100%', minHeight: '280px' }}
    />
  );
});

SSHTerminal.displayName = 'SSHTerminal';
export default SSHTerminal;
