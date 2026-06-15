import React from 'react';
import { BrowserRouter as Router, Routes, Route, NavLink, Navigate } from 'react-router-dom';
import { Activity, Cpu, Layers } from 'lucide-react';
import HardwareMode from './pages/HardwareMode';
import PipelineMode from './pages/PipelineMode';

function App() {
  return (
    <Router>
      <div className="app-container">
        {/* Background Orbs */}
        <div className="bg-orb orb-1"></div>
        <div className="bg-orb orb-2"></div>

        {/* Sidebar */}
        <aside className="sidebar">
          <div style={{ marginBottom: '3rem' }}>
            <h1 className="glow-text" style={{ fontSize: '1.5rem', fontWeight: '700', marginBottom: '0.5rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
              <Activity size={24} color="var(--accent-cyan)" />
              Control Center
            </h1>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.85rem' }}>Underwater Image Processing</p>
          </div>

          <nav style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
            <NavLink 
              to="/hardware" 
              className={({isActive}) => isActive ? 'btn-glass active-nav' : 'btn-glass'}
              style={({isActive}) => ({
                justifyContent: 'flex-start',
                background: isActive ? 'rgba(0, 242, 254, 0.1)' : 'rgba(255, 255, 255, 0.05)',
                borderColor: isActive ? 'var(--accent-cyan)' : 'var(--glass-border)',
                color: isActive ? 'var(--accent-cyan)' : 'var(--text-primary)',
              })}
            >
              <Cpu size={20} />
              Hardware & Streams
            </NavLink>

            <NavLink 
              to="/pipeline" 
              className={({isActive}) => isActive ? 'btn-glass active-nav' : 'btn-glass'}
              style={({isActive}) => ({
                justifyContent: 'flex-start',
                background: isActive ? 'rgba(79, 172, 254, 0.1)' : 'rgba(255, 255, 255, 0.05)',
                borderColor: isActive ? 'var(--accent-blue)' : 'var(--glass-border)',
                color: isActive ? 'var(--accent-blue)' : 'var(--text-primary)',
              })}
            >
              <Layers size={20} />
              AI & Pipeline
            </NavLink>
          </nav>

          <div style={{ marginTop: 'auto', paddingTop: '2rem', borderTop: '1px solid var(--glass-border)' }}>
            <div className="flex-between" style={{ fontSize: '0.8rem', color: 'var(--text-secondary)' }}>
              <span>System Status</span>
              <span className="badge online" style={{ fontSize: '0.6rem', padding: '0.1rem 0.4rem' }}>All Systems Go</span>
            </div>
          </div>
        </aside>

        {/* Main Content Area */}
        <main className="main-content">
          <Routes>
            <Route path="/" element={<Navigate to="/hardware" replace />} />
            <Route path="/hardware" element={<HardwareMode />} />
            <Route path="/pipeline" element={<PipelineMode />} />
          </Routes>
        </main>
      </div>
    </Router>
  );
}

export default App;
