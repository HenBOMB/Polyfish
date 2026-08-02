import { useState, useEffect, useMemo } from 'react';
import { Routes, Route, NavLink, Navigate } from 'react-router-dom';
import MetricChart from './components/ui/MetricChart';
import EloLadderPage from './components/ui/EloLadderPage';
import './index.css';

interface GameState {
  evaluation?: {
    advantage: number;
  };
  policyDistribution?: Record<string, number>;
  mctsAnalysis?: {
    type?: 'heuristic' | 'gumbel';
    total_iterations: number;
    evaluations: any[];
    principal_variation?: string[];
  };
  state?: {
    settings?: {
      mode: number;
    };
  };
}

interface TrainStatus {
  isRunning: boolean;
  pid: number | null;
  log: string;
  totalIterations?: number | null;
}

interface Milestone {
  id: string;
  targetIter: number;
  message: string;
}

const getModeName = (mode?: number) => {
  switch (mode) {
    case 1:
    case 3: return 'Perfection';
    case 2:
    case 4: return 'Domination';
    case 5: return 'Custom';
    case 6: return 'Sandbox';
    case 7: return 'Tutorial';
    default: return `Unknown (${mode})`;
  }
};

function App() {
  const [gameState, setGameState] = useState<GameState | null>(null);
  const [trainStatus, setTrainStatus] = useState<TrainStatus | null>(null);
  const [metrics, setMetrics] = useState<any[]>([]);
  const [tempo, setTempo] = useState<any>({});
  const [metricsExtra, setMetricsExtra] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [cpuUsage, setCpuUsage] = useState<number[]>([]);
  const [cores, setCores] = useState<number>(12);
  const [windowSize, setWindowSize] = useState<number>(20);

  const [tribes, setTribes] = useState<string[]>(['Imperius', 'Imperius']);
  const [iterations, setIterations] = useState<number>(500); // Mirrored from run_training_loop.sh
  const [learningRate, setLearningRate] = useState<number>(0.001);
  const [mctsIters, setMctsIters] = useState<number>(64); // Mirrored from run_training_loop.sh
  const [gamemode, setGamemode] = useState<number>(2);
  const [milestones, setMilestones] = useState<Milestone[]>([]);

  // New Advanced Setting states
  const [trainChunkFiles, setTrainChunkFiles] = useState<number>(10); // Mirrored from ARCHIVE_KEEP
  const [valueTrustRampIters, setValueTrustRampIters] = useState<number>(30); // Mirrored from VALUE_TRUST_RAMP_ITERS
  const [detachValueTrunk, setDetachValueTrunk] = useState<number>(1);
  const [rewardShaping, setRewardShaping] = useState<boolean>(false);
  const [gamesPerIter, setGamesPerIter] = useState<number>(64);
  const [epochs, setEpochs] = useState<number>(1);
  const [resume, setResume] = useState<boolean>(true);

  const [acknowledged, setAcknowledged] = useState<string[]>(() => {
    try { return JSON.parse(localStorage.getItem('ackMilestones') || '[]'); } catch { return []; }
  });
  const [pendingMilestone, setPendingMilestone] = useState<Milestone | null>(null);

  const [isClassicTheme, setIsClassicTheme] = useState<boolean>(() => {
    return localStorage.getItem('theme-classic') === 'true';
  });

  useEffect(() => {
    if (isClassicTheme) {
      document.body.classList.add('theme-classic');
      localStorage.setItem('theme-classic', 'true');
    } else {
      document.body.classList.remove('theme-classic');
      localStorage.setItem('theme-classic', 'false');
    }
  }, [isClassicTheme]);

  const updateConfig = async (updates: Partial<{
    cores: number, tribes: string[], iterations: number, learningRate: number, mctsIters: number, gamemode: number, milestones: Milestone[],
    trainChunkFiles: number, valueTrustRampIters: number, detachValueTrunk: number, rewardShaping: boolean, gamesPerIter: number, epochs: number, resume: boolean
  }>) => {
    const newConfig = {
      cores, tribes, iterations, learningRate, mctsIters, gamemode, milestones,
      trainChunkFiles, valueTrustRampIters, detachValueTrunk, rewardShaping, gamesPerIter, epochs, resume,
      ...updates
    };
    await fetch('http://localhost:3000/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(newConfig)
    }).catch(console.error);
  };

  useEffect(() => {
    // Fetch initial config
    fetch('http://localhost:3000/config')
      .then(res => res.json())
      .then(data => {
        if (data.cores) setCores(data.cores);
        if (data.tribes) setTribes(data.tribes);
        if (data.iterations) setIterations(data.iterations);
        if (data.learningRate) setLearningRate(data.learningRate);
        if (data.mctsIters) setMctsIters(data.mctsIters);
        if (data.gamemode) setGamemode(data.gamemode);
        if (data.milestones) setMilestones(data.milestones);

        if (data.trainChunkFiles !== undefined) setTrainChunkFiles(data.trainChunkFiles);
        if (data.valueTrustRampIters !== undefined) setValueTrustRampIters(data.valueTrustRampIters);
        if (data.detachValueTrunk !== undefined) setDetachValueTrunk(data.detachValueTrunk);
        if (data.rewardShaping !== undefined) setRewardShaping(data.rewardShaping);
        if (data.gamesPerIter !== undefined) setGamesPerIter(data.gamesPerIter);
        if (data.epochs !== undefined) setEpochs(data.epochs);
        if (data.resume !== undefined) setResume(data.resume);
      })
      .catch(console.error);

    // Poll the game state, training status, and metrics every 1 second
    const pollInterval = setInterval(async () => {
      try {
        const [stateRes, trainRes, metricsRes, cpuRes] = await Promise.all([
          fetch('http://localhost:3000/current').catch(() => null),
          fetch('http://localhost:3000/train/status').catch(() => null),
          fetch('http://localhost:3000/metrics').catch(() => null),
          fetch('http://localhost:3000/system/cpu').catch(() => null),
        ]);

        if (cpuRes && cpuRes.ok) {
          const cpuData = await cpuRes.json();
          setCpuUsage(cpuData.cores || []);
        }

        if (stateRes && stateRes.ok) {
          const stateData = await stateRes.json();
          setGameState(prevState => ({
            ...stateData,
            policyDistribution: stateData.policyDistribution || prevState?.policyDistribution,
            mctsAnalysis: stateData.mctsAnalysis || prevState?.mctsAnalysis
          }));
          setError(null);
        } else {
          setError('Backend disconnected or not responding (Game State).');
        }

        if (trainRes && trainRes.ok) {
          const trainData = await trainRes.json();
          setTrainStatus(trainData);
        }

        if (metricsRes && metricsRes.ok) {
          const metricsData = await metricsRes.json();
          setMetrics(metricsData.metrics || []);
        }
      } catch (err) {
        setError('Failed to fetch telemetry from Rust backend.');
      }
    }, 1000);

    return () => clearInterval(pollInterval);
  }, []);

  const triggerAutostep = async () => {
    try {
      const res = await fetch('http://localhost:3000/autostep', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ iterations: 400 }),
      });
      if (res.ok) {
        const data = await res.json();
        setGameState(data);
      }
    } catch (err) {
      console.error("Failed to autostep:", err);
    }
  };

  const triggerAnalysis = async () => {
    try {
      const res = await fetch('http://localhost:3000/autostep', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ iterations: mctsIters, dry_run: true }),
      });
      if (res.ok) {
        const data = await res.json();
        setGameState(prevState => ({
          ...prevState,
          policyDistribution: data.policyDistribution,
          mctsAnalysis: data.mctsAnalysis
        }));
      }
    } catch (err) {
      console.error("Failed to analyze:", err);
    }
  };


  // Per-role tempo curves sidecar (run_id -> iter -> role -> turn -> fields),
  // plus CSV columns missing from the running server's /metrics schema.
  // Both change once per training iteration, so a slow poll is plenty.
  useEffect(() => {
    const fetchTempo = () => {
      fetch('/api/tempo-by-turn')
        .then(res => (res.ok ? res.json() : {}))
        .then(setTempo)
        .catch(() => { });
      fetch('/api/metrics-extra')
        .then(res => (res.ok ? res.json() : []))
        .then(setMetricsExtra)
        .catch(() => { });
    };
    fetchTempo();
    const id = setInterval(fetchTempo, 15000);
    return () => clearInterval(id);
  }, []);

  // Rows for the newest run only — /metrics spans multiple runs, so charts
  // would otherwise mix the tail of the previous run into "Latest N".
  const runMetrics = useMemo(() => {
    if (metrics.length === 0) return metrics;
    const lastRun = metrics[metrics.length - 1].run_id;
    if (lastRun !== undefined) return metrics.filter(m => m.run_id === lastRun);
    // Older backends omit run_id: treat the last iteration-number reset as the run start.
    let start = 0;
    for (let i = 1; i < metrics.length; i++) {
      if (metrics[i].iteration <= metrics[i - 1].iteration) start = i;
    }
    return metrics.slice(start);
  }, [metrics]);

  // Flatten the tempo sidecar into per-iteration rows for MetricChart:
  // "net" = the training net's seats (model + model_vs_anchor, n-weighted),
  // "gre" = the Greedy anchor seat — probed at fixed turns.
  const tempoRows = useMemo(() => {
    if (runMetrics.length === 0) return [];
    const lastRun = runMetrics[runMetrics.length - 1].run_id;
    const runTempo = lastRun !== undefined ? tempo?.[String(lastRun)] : undefined;
    if (!runTempo) return [];
    const probe = (roles: any, roleNames: string[], turn: number, field: string) => {
      let sum = 0, n = 0;
      for (const r of roleNames) {
        const turns = roles[r];
        if (!turns) continue;
        const keys = Object.keys(turns).map(Number).filter(Number.isFinite); // skip "_totals"
        if (keys.length === 0) continue;
        let best = keys[0];
        for (const k of keys) if (Math.abs(k - turn) < Math.abs(best - turn)) best = k;
        if (Math.abs(best - turn) > 3) continue; // games ended well before this probe
        const d = turns[String(best)];
        const w = d.n ?? 1;
        sum += d[field] * w;
        n += w;
      }
      return n > 0 ? sum / n : undefined;
    };
    // Per-player-game totals from the role's "_totals" block (unbiased vs
    // reading the last turn key, which undercounts games that ended early).
    const probeTotals = (roles: any, roleNames: string[], field: string) => {
      let sum = 0, n = 0;
      for (const r of roleNames) {
        const tot = roles[r]?.['_totals'];
        if (!tot || typeof tot[field] !== 'number') continue;
        const w = tot.n_games ?? 1;
        sum += tot[field] * w;
        n += w;
      }
      return n > 0 ? sum / n : undefined;
    };
    const NET = ['model', 'model_vs_anchor'];
    // Net seats in vs-Greedy games ONLY. Combat comparisons must use this
    // pool: in mirror games every net kill is another net seat's death, so
    // NET-pooled kill/loss series are pinned symmetric by construction.
    const VG = ['model_vs_anchor'];
    const GRE = ['anchor'];
    return Object.keys(runTempo)
      .map(Number)
      .sort((a, b) => a - b)
      .map(it => {
        const roles = runTempo[String(it)];
        const row: any = { iteration: it };
        for (const [prefix, roleNames] of [['net', NET], ['netvg', VG], ['gre', GRE]] as const) {
          const names = roleNames as unknown as string[];
          for (const t of [10, 15, 20, 25]) {
            for (const f of ['cities', 'spt', 'units', 'army_stars', 'revealed', 'techs']) {
              row[`${prefix}_${f}_t${t}`] = probe(roles, names, t, f);
            }
          }
          row[`${prefix}_trained_end`] = probeTotals(roles, names, 'trained');
          row[`${prefix}_granted_end`] = probeTotals(roles, names, 'granted');
          row[`${prefix}_lost_end`] = probeTotals(roles, names, 'lost');
          row[`${prefix}_stars_lost_end`] = probeTotals(roles, names, 'stars_lost');
          row[`${prefix}_army_stars_end`] = probeTotals(roles, names, 'army_stars_end');
          row[`${prefix}_kills_end`] = probeTotals(roles, names, 'kills');
        }
        return row;
      });
  }, [tempo, runMetrics]);

  // CSV rows + tempo-derived fields joined by iteration, so one chart can
  // mix both sources (e.g. net counters from CSV, greedy's from the sidecar).
  // metrics-extra fills columns the running server's /metrics doesn't emit;
  // spread-order keeps a real /metrics value when both provide one.
  const combinedRows = useMemo(() => {
    if (runMetrics.length === 0) return tempoRows;
    const lastRun = runMetrics[runMetrics.length - 1].run_id;
    const byIter = new Map(tempoRows.map((r: any) => [r.iteration, r]));
    const extraByIter = new Map(
      metricsExtra
        .filter((r: any) => lastRun === undefined || String(r.run_id) === String(lastRun))
        .map((r: any) => [r.iteration, r])
    );
    // `Number(null)` is 0, so null/blank must be rejected before coercing —
    // the server sends null for a column a row predates.
    const num = (v: any) => {
      if (v === null || v === undefined || v === '') return undefined;
      const n = Number(v);
      return Number.isFinite(n) ? n : undefined;
    };
    const divide = (spt: any, cities: any) => {
      const s = num(spt), c = num(cities);
      return s !== undefined && c !== undefined && c > 0 ? s / c : undefined;
    };
    // self_play emits -1 for "no seat reached this" — a gap, not a data point.
    const noData = (v: any) => {
      const n = num(v);
      return n !== undefined && n >= 0 ? n : undefined;
    };
    const pct = (v: any) => {
      const n = num(v);
      return n === undefined ? undefined : n * 100;
    };
    return runMetrics.map(m => {
      const row: any = {
        ...(extraByIter.get(m.iteration) ?? {}),
        ...m,
        ...(byIter.get(m.iteration) ?? {}),
      };
      for (const k of ['villages_t2c_first', 'villages_t2c_first_cond',
                       't2c_2nd_turn', 't2c_3rd_turn', 't2c_4th_turn']) {
        row[k] = noData(row[k]);
      }
      // Rates are 0-1 on the wire; charts read as percentages.
      row.t2c_2nd_pct = pct(row.t2c_2nd_rate);
      row.t2c_3rd_pct = pct(row.t2c_3rd_rate);
      row.t2c_4th_pct = pct(row.t2c_4th_rate);
      row.villages_first_pct = pct(row.villages_first_rate);
      // Derived, not tracked separately: SPT decomposed into cities x
      // income-per-city. Free division of two already-tracked fields — the
      // metric that actually located the Jul 2026 expansion-pace deficit
      // (income/city was healthy; city count was the gap), so it's worth
      // a first-class trend rather than re-deriving ad hoc each time.
      row.net_spt_per_city_t10 = divide(row.net_spt_t10, row.net_cities_t10);
      row.net_spt_per_city_t20 = divide(row.net_spt_t20, row.net_cities_t20);
      row.gre_spt_per_city_t10 = divide(row.gre_spt_t10, row.gre_cities_t10);
      row.gre_spt_per_city_t20 = divide(row.gre_spt_t20, row.gre_cities_t20);
      // Army composition. Absolute ratios with no opponent term, so unlike
      // contested counts they can move in mirror self-play — measured
      // ~1.5%/iteration noise against ~2x headroom vs greedy (Jul 2026).
      // Both sides derived from tempo so the reference line is apples-to-apples.
      for (const t of [15, 25]) {
        row[`net_unit_worth_t${t}`] = divide(row[`net_army_stars_t${t}`], row[`net_units_t${t}`]);
        row[`gre_unit_worth_t${t}`] = divide(row[`gre_army_stars_t${t}`], row[`gre_units_t${t}`]);
        row[`net_army_per_city_t${t}`] = divide(row[`net_army_stars_t${t}`], row[`net_cities_t${t}`]);
        row[`gre_army_per_city_t${t}`] = divide(row[`gre_army_stars_t${t}`], row[`gre_cities_t${t}`]);
      }
      // Unit preservation: units produced per unit lost, so >1 means the army
      // is growing and higher is better. Numerator is `trained` (Summon) only,
      // matching the trained series — granted units (~3% of production) are
      // excluded, so this slightly understates units put at risk.
      row.net_trained_per_lost = divide(row.net_trained_end, row.net_lost_end);
      row.netvg_trained_per_lost = divide(row.netvg_trained_end, row.netvg_lost_end);
      row.gre_trained_per_lost = divide(row.gre_trained_end, row.gre_lost_end);
      // K/D vs Greedy, both sides from the same anchor games.
      row.netvg_kd = divide(row.netvg_kills_end, row.netvg_lost_end);
      row.gre_kd = divide(row.gre_kills_end, row.gre_lost_end);
      return row;
    });
  }, [runMetrics, tempoRows, metricsExtra]);

  const currentIter = useMemo(() => {
    let iter = 0;
    if (trainStatus?.isRunning) {
      if (runMetrics.length > 0) {
        iter = runMetrics[runMetrics.length - 1].iteration;
      }
      const iterMatches = trainStatus.log.match(/Starting Iteration (\d+)/g);
      if (iterMatches && iterMatches.length > 0) {
        const matchText = iterMatches[iterMatches.length - 1];
        const parsedIter = parseInt(matchText.replace('Starting Iteration ', ''), 10);
        if (!isNaN(parsedIter) && parsedIter > iter) {
          iter = parsedIter;
        }
      }
    }
    return iter;
  }, [runMetrics, trainStatus]);

  useEffect(() => {
    const script = document.createElement('script');
    script.src = 'https://cdn.jsdelivr.net/npm/canvas-confetti@1.6.0/dist/confetti.browser.min.js';
    script.async = true;
    document.head.appendChild(script);
    return () => { document.head.removeChild(script); };
  }, []);

  useEffect(() => {
    if (currentIter > 0) {
      const reached = milestones.find(m => currentIter >= m.targetIter && !acknowledged.includes(m.id));
      if (reached && !pendingMilestone) {
        setPendingMilestone(reached);
      }
    }
  }, [currentIter, milestones, acknowledged, pendingMilestone]);

  const triggerConfetti = () => {
    if ((window as any).confetti) {
      const duration = 5 * 1000;
      const animationEnd = Date.now() + duration;
      const defaults = { startVelocity: 30, spread: 360, ticks: 60, zIndex: 10000 };

      const randomInRange = (min: number, max: number) => Math.random() * (max - min) + min;

      const interval: any = setInterval(function () {
        const timeLeft = animationEnd - Date.now();
        if (timeLeft <= 0) return clearInterval(interval);

        const particleCount = 50 * (timeLeft / duration);
        (window as any).confetti(Object.assign({}, defaults, {
          particleCount,
          origin: { x: randomInRange(0.1, 0.3), y: Math.random() - 0.2 }
        }));
        (window as any).confetti(Object.assign({}, defaults, {
          particleCount,
          origin: { x: randomInRange(0.7, 0.9), y: Math.random() - 0.2 }
        }));
      }, 250);
    }
  };
  // Planned run length from the live process's -i flag (via /train/status);
  // config.json's `iterations` is only a fallback for older backends.
  const plannedIters = trainStatus?.totalIterations ?? iterations;
  const runStartIter = runMetrics.length > 0 ? runMetrics[0].iteration : 1;
  const finalIter = runStartIter + plannedIters - 1;
  const progressPercent = plannedIters > 0 ? Math.min(100, Math.max(0, ((currentIter - runStartIter + 1) / plannedIters) * 100)) : 0;

  // Calculate Speed
  let itersPerHour = 0;
  let gamesPerMinute = 0;
  if (runMetrics.length > 1) {
    const recentMetrics = runMetrics.slice(-10);
    const startMetric = recentMetrics[0];
    const endMetric = recentMetrics[recentMetrics.length - 1];
    const tStart = typeof startMetric.timestamp === 'string' ? Date.parse(startMetric.timestamp) / 1000 : startMetric.timestamp;
    const tEnd = typeof endMetric.timestamp === 'string' ? Date.parse(endMetric.timestamp) / 1000 : endMetric.timestamp;
    const timeDiffSeconds = tEnd - tStart;
    if (timeDiffSeconds > 0) {
      const iterDiff = endMetric.iteration - startMetric.iteration;
      itersPerHour = (iterDiff / timeDiffSeconds) * 3600;
      gamesPerMinute = (itersPerHour * gamesPerIter) / 60;
    }
  }

  return (
    <div className="dashboard-layout">
      {pendingMilestone && (
        <div className="milestone-overlay">
          <div className="milestone-content">
            <div className="milestone-title">Milestone Reached!</div>
            <div className="milestone-desc">{pendingMilestone.message}</div>
            <button
              className="milestone-btn"
              onClick={() => {
                triggerConfetti();
                const newAck = [...acknowledged, pendingMilestone.id];
                setAcknowledged(newAck);
                localStorage.setItem('ackMilestones', JSON.stringify(newAck));
                setPendingMilestone(null);
              }}
            >
              Claim Reward & Continue
            </button>
          </div>
        </div>
      )}
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="sidebar-title">Polyfish AI</div>
        <nav style={{ display: 'flex', flexDirection: 'column', gap: '8px', marginTop: '20px' }}>
          <NavLink to="/" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`} end>Overview</NavLink>
          <NavLink to="/metrics" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>Self-Play Metrics</NavLink>
          <NavLink to="/mcts" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>Gumbel Stats</NavLink>
          <NavLink to="/elo-ladder" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>Elo Ladder</NavLink>
          <NavLink to="/settings" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>Settings</NavLink>
          <NavLink to="/simulator" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>Simulator</NavLink>
          <NavLink to="/legacy-training" className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>Legacy Dashboard</NavLink>
        </nav>

        <div style={{ marginTop: 'auto', padding: '20px', borderTop: '1px solid var(--border-subtle)' }}>
          <div style={{ fontSize: '0.8rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>System Status</div>
          <div style={{ display: 'flex', alignItems: 'center', marginTop: '8px', fontFamily: 'var(--font-mono)', fontSize: '0.9rem', color: 'var(--text-main)' }}>
            <div className={`pulse-indicator ${trainStatus?.isRunning ? '' : 'idle'}`}></div>
            {trainStatus?.isRunning ? 'ONLINE' : 'STANDBY'}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-content">
        <header style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start' }}>
          <div>
            <h1 className="header-title">1v1 Self-Play Training Console</h1>
            <p style={{ color: 'var(--text-muted)', fontSize: '1rem', fontFamily: 'var(--font-mono)', marginTop: '4px', display: 'flex', alignItems: 'center', gap: '8px' }}>
              {!error ? (
                <div className="pulse-indicator" style={{ margin: 0 }}></div>
              ) : (
                <div className="pulse-indicator idle" style={{ margin: 0 }}></div>
              )}
              {trainStatus?.isRunning ? `> PID: ${trainStatus.pid} // Core sequence active` : (!error ? '> Backend online // Awaiting training initialization' : '> Backend offline // System idle')}
            </p>
          </div>
          <div style={{ display: 'flex', gap: '24px', alignItems: 'center' }}>
            <div className="theme-toggle-container">
              <span title="Cyber UI" style={{ fontSize: '1rem', opacity: !isClassicTheme ? 1 : 0.4 }}>⚡</span>
              <label className="theme-toggle">
                <input
                  type="checkbox"
                  checked={isClassicTheme}
                  onChange={() => setIsClassicTheme(!isClassicTheme)}
                />
                <span className="slider"></span>
              </label>
              <span title="Clean Mode" style={{ fontSize: '1rem', opacity: isClassicTheme ? 1 : 0.4 }}>🌙</span>
            </div>
            {!error ? (
              <button
                className="cyber-button"
                disabled
              >
                Server Online
              </button>
            ) : (
              <button
                onClick={async () => {
                  await fetch('/api/start-server', { method: 'POST' }).catch(console.error);
                }}
                className="cyber-button"
              >
                Start Server
              </button>
            )}

            {trainStatus?.isRunning ? (
              <button
                className="cyber-button"
                disabled={!!error}
                style={{ borderColor: 'var(--neon-red)', color: 'var(--neon-red)', boxShadow: '0 0 10px rgba(255,42,42,0.2) inset' }}
                onClick={async () => {
                  if (window.confirm("Are you sure you want to halt the training sequence? Unsaved progress in the current iteration may be lost.")) {
                    await fetch('http://localhost:3000/train/halt', { method: 'POST' }).catch(console.error);
                  }
                }}
              >
                Halt 1v1 Self-Play
              </button>
            ) : (
              <button
                onClick={async () => {
                  await fetch('http://localhost:3000/train', { method: 'POST' }).catch(console.error);
                }}
                className="cyber-button purple"
                disabled={!!error}
              >
                Run 1v1 Self-Play
              </button>
            )}
          </div>
        </header>

        {/* Progress Bar */}
        {trainStatus?.isRunning && (
          <div style={{ marginTop: '20px', marginBottom: '20px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: '8px', fontSize: '0.85rem', fontFamily: 'var(--font-mono)', color: 'var(--neon-cyan)' }}>
              <span>TRAINING PROGRESS // ITERATION {currentIter} OF {finalIter}</span>
              <div style={{ display: 'flex', gap: '16px' }}>
                <span style={{ color: 'var(--text-muted)' }}>SPEED: {itersPerHour.toFixed(1)} ITERS/HR // {gamesPerMinute.toFixed(1)} GAMES/MIN</span>
                <span>{progressPercent.toFixed(1)}%</span>
              </div>
            </div>
            <div style={{ width: '100%', height: '8px', background: 'rgba(255, 255, 255, 0.05)', borderRadius: '4px', overflow: 'hidden', border: '1px solid var(--border-subtle)' }}>
              <div
                className="progress-bar-fill"
                style={{
                  width: `${progressPercent}%`,
                  height: '100%',
                  background: 'var(--neon-cyan)',
                  boxShadow: '0 0 10px var(--neon-cyan)',
                  transition: 'width 0.5s ease'
                }}
              ></div>
            </div>
          </div>
        )}

        {error && (
          <div style={{ background: 'rgba(255, 42, 42, 0.1)', color: 'var(--neon-red)', padding: '16px', borderRadius: '4px', border: '1px solid var(--neon-red)', fontFamily: 'var(--font-mono)' }}>
            [ERROR] {error}
          </div>
        )}

        <Routes>
          <Route path="/" element={
            <>
              <section className="kpi-grid" style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '20px', marginBottom: '24px' }}>
                {/* Row 1: High Level Training Outcomes */}
                <>
                  <div className="card" style={{ gridColumn: 'span 2', background: 'linear-gradient(135deg, rgba(255, 42, 42, 0.1) 0%, rgba(0,0,0,0.5) 100%)', borderColor: 'var(--neon-red)' }}>
                    <h2 className="card-title">Military Averages (Last Iter)</h2>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '10px', marginTop: '8px' }}>
                      <div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>CAPTURES</div>
                        <div style={{ color: 'var(--neon-red)', fontSize: '1.5rem', fontWeight: 700, textShadow: '0 0 10px rgba(255,42,42,0.4)' }}>
                          {metrics.length > 0 ? metrics[metrics.length - 1].avg_captures.toFixed(1) : '0.0'}
                        </div>
                      </div>
                      <div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>ATTACKS</div>
                        <div style={{ color: 'var(--neon-red)', fontSize: '1.5rem', fontWeight: 700, textShadow: '0 0 10px rgba(255,42,42,0.4)' }}>
                          {metrics.length > 0 ? metrics[metrics.length - 1].avg_attacks.toFixed(1) : '0.0'}
                        </div>
                      </div>
                      <div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>ABILITIES</div>
                        <div style={{ color: 'var(--neon-red)', fontSize: '1.5rem', fontWeight: 700, textShadow: '0 0 10px rgba(255,42,42,0.4)' }}>
                          {metrics.length > 0 ? metrics[metrics.length - 1].avg_ability.toFixed(1) : '0.0'}
                        </div>
                      </div>
                      <div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>STEPS</div>
                        <div style={{ color: 'var(--neon-red)', fontSize: '1.5rem', fontWeight: 700, textShadow: '0 0 10px rgba(255,42,42,0.4)' }}>
                          {metrics.length > 0 ? metrics[metrics.length - 1].avg_steps.toFixed(1) : '0.0'}
                        </div>
                      </div>
                    </div>
                    <div className="card-trend-up" style={{ color: 'var(--neon-red)', marginTop: 'auto' }}>
                      {metrics.length > 0 ? metrics[metrics.length - 1].avg_harvests.toFixed(1) : '0.0'} HARVESTS | {metrics.length > 0 ? metrics[metrics.length - 1].avg_builds.toFixed(1) : '0.0'} BUILDS | {metrics.length > 0 ? metrics[metrics.length - 1].avg_research.toFixed(1) : '0.0'} TECHS
                    </div>
                  </div>
                  <div className="card" style={{ gridColumn: 'span 2', background: 'linear-gradient(135deg, rgba(74, 222, 128, 0.1) 0%, rgba(0,0,0,0.5) 100%)', borderColor: '#4ade80' }}>
                    <h2 className="card-title">Economy Averages (Last Iter)</h2>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(4, 1fr)', gap: '10px', marginTop: '8px' }}>
                      <div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>HARVESTS</div>
                        <div style={{ color: '#4ade80', fontSize: '1.5rem', fontWeight: 700, textShadow: '0 0 10px rgba(74,222,128,0.4)' }}>
                          {metrics.length > 0 ? metrics[metrics.length - 1].avg_harvests.toFixed(1) : '0.0'}
                        </div>
                      </div>
                      <div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>BUILDS</div>
                        <div style={{ color: '#4ade80', fontSize: '1.5rem', fontWeight: 700, textShadow: '0 0 10px rgba(74,222,128,0.4)' }}>
                          {metrics.length > 0 ? metrics[metrics.length - 1].avg_builds.toFixed(1) : '0.0'}
                        </div>
                      </div>
                      <div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>TECHS</div>
                        <div style={{ color: '#4ade80', fontSize: '1.5rem', fontWeight: 700, textShadow: '0 0 10px rgba(74,222,128,0.4)' }}>
                          {metrics.length > 0 ? metrics[metrics.length - 1].avg_research.toFixed(1) : '0.0'}
                        </div>
                      </div>
                      <div>
                        <div style={{ color: 'var(--text-muted)', fontSize: '0.8rem', fontFamily: 'var(--font-mono)' }}>AVG SCORE</div>
                        <div style={{ color: '#4ade80', fontSize: '1.5rem', fontWeight: 700, textShadow: '0 0 10px rgba(74,222,128,0.4)' }}>
                          {metrics.length > 0 ? metrics[metrics.length - 1].avg_score.toFixed(0) : '0'}
                        </div>
                      </div>
                    </div>
                    <div className="card-trend-up" style={{ color: '#4ade80', marginTop: 'auto' }}>
                      MAX SCORE: {metrics.length > 0 ? metrics[metrics.length - 1].max_score.toFixed(0) : '0'}
                    </div>
                  </div>
                </>

                <div className="card" style={{ gridColumn: 'span 1', background: 'linear-gradient(135deg, rgba(0, 240, 255, 0.1) 0%, rgba(0,0,0,0.5) 100%)', borderColor: 'var(--neon-cyan)' }}>
                  <h2 className="card-title">Total Games Played</h2>
                  <div className="card-value" style={{ fontSize: '2.5rem', color: 'var(--neon-cyan)' }}>
                    {currentIter * gamesPerIter}
                  </div>
                  <div className="card-trend-up" style={{ color: 'var(--neon-cyan)' }}>LIFETIME 1V1 SELF-PLAY // LOCAL</div>
                </div>

                {/* Row 2: Current Game Inference Diagnostics */}
                <div className="card" style={{ gridColumn: 'span 1', background: 'linear-gradient(135deg, rgba(57, 255, 20, 0.1) 0%, rgba(0,0,0,0.5) 100%)', borderColor: 'var(--neon-green)' }}>
                  <h2 className="card-title">P1 Advantage Score</h2>
                  <div className="card-value" style={{ fontSize: '2rem', color: 'var(--neon-green)', textShadow: '0 0 15px rgba(57, 255, 20, 0.4)' }}>
                    {gameState?.evaluation?.advantage !== undefined ? gameState.evaluation.advantage.toFixed(4) : '0.0000'}
                  </div>
                  <div className="card-trend-up" style={{ color: 'var(--neon-green)' }}>V-HEAD EVAL // TENSOR</div>
                </div>

                <div className="card" style={{ gridColumn: 'span 1', background: 'linear-gradient(135deg, rgba(255, 115, 0, 0.1) 0%, rgba(0,0,0,0.5) 100%)', borderColor: 'var(--neon-orange)' }}>
                  <h2 className="card-title">Network Loss</h2>
                  <div className="card-value" style={{ color: 'var(--neon-orange)', textShadow: '0 0 15px rgba(255, 115, 0, 0.4)' }}>
                    {metrics.length > 0 ? metrics[metrics.length - 1].loss.toFixed(4) : '0.0000'}
                  </div>
                  <div className="card-trend-up" style={{ color: 'var(--neon-orange)' }}>TRAINING LOOP // ERROR</div>
                </div>
              </section>

              {/* Charts Grid */}
              <section className="chart-grid">
                <div className="card" style={{ gridColumn: 'span 2' }}>
                  <h2 className="card-title">Engine Output Stream</h2>
                  <div className="chart-placeholder" style={{
                    justifyContent: 'flex-start',
                    alignItems: 'flex-start',
                    padding: '20px',
                    overflowY: 'auto',
                    textAlign: 'left'
                  }}>
                    <pre style={{ margin: 0, color: 'var(--text-main)', fontSize: '0.85rem', lineHeight: '1.4' }}>
                      {trainStatus?.log ? trainStatus.log.slice(-5000) : '> Waiting for process to start...'}
                    </pre>
                  </div>
                </div>
                <div className="card">
                  <h2 className="card-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    Live Policy Distribution
                    <button
                      onClick={triggerAnalysis}
                      className="cyber-button"
                      style={{ fontSize: '0.7rem', padding: '4px 8px', minWidth: 'auto', border: '1px solid var(--neon-cyan)', background: 'transparent', color: 'var(--neon-cyan)', margin: 0 }}
                    >
                      ANALYZE STATE
                    </button>
                  </h2>
                  <div className="chart-placeholder" style={{
                    flexDirection: 'column',
                    justifyContent: 'flex-start',
                    padding: '20px',
                    overflowY: 'auto'
                  }}>
                    {(() => {
                      if (!gameState?.policyDistribution) return null;

                      // Filter out zeroes, sort, and get top 10
                      const validPolicies = Object.entries(gameState.policyDistribution)
                        .filter(([, prob]) => typeof prob === 'number' && prob > 0.0001)
                        .sort(([, a], [, b]) => (b as number) - (a as number))
                        .slice(0, 10);

                      if (validPolicies.length === 0) {
                        return (
                          <div style={{ color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '8px', margin: 'auto' }}>
                            <div className="pulse-indicator"></div> WAITING FOR POLICY DATA...
                          </div>
                        );
                      }

                      return validPolicies.map(([key, prob]) => {
                        const numProb = prob as number;
                        return (
                          <div key={key} style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', width: '100%', marginBottom: '12px' }}>
                            <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>MOV_{key.padStart(3, '0')}</span>
                            <div style={{ flex: 1, margin: '0 16px', height: '4px', background: 'rgba(0,0,0,0.5)', borderRadius: '2px', overflow: 'hidden' }}>
                              <div style={{ height: '100%', width: `${numProb * 100}%`, background: 'var(--neon-cyan)', boxShadow: '0 0 8px var(--neon-cyan)' }}></div>
                            </div>
                            <span style={{ color: 'var(--neon-cyan)', fontSize: '0.9rem', width: '48px', textAlign: 'right' }}>{(numProb * 100).toFixed(1)}%</span>
                          </div>
                        );
                      });
                    })() || (
                        <div style={{ color: 'var(--text-muted)', display: 'flex', alignItems: 'center', gap: '8px', marginTop: 'auto', marginBottom: 'auto' }}>
                          <div className="pulse-indicator"></div> AWAITING INFERENCE...
                        </div>
                      )}
                  </div>
                </div>
              </section>
            </>
          } />

          <Route path="/metrics" element={
            <section>
              <div className="metrics-page-header">
                <div style={{ display: 'flex', alignItems: 'center', gap: '16px' }}>
                  <div>
                    <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)', fontSize: '0.9rem', fontWeight: 600, letterSpacing: '0.05em', marginRight: '8px' }}>Games:</span>
                    <select className="game-filter-select" defaultValue="selfplay" disabled={!!error}>
                      <option value="selfplay">1v1 Self-play only</option>
                    </select>
                  </div>
                  <div>
                    <span style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-muted)', fontSize: '0.9rem', fontWeight: 600, letterSpacing: '0.05em', marginRight: '8px' }}>Window:</span>
                    <select
                      className="game-filter-select"
                      value={windowSize}
                      onChange={(e) => setWindowSize(Number(e.target.value))}
                      disabled={!!error}
                    >
                      <option value={20}>Latest 20 iters</option>
                      <option value={50}>Latest 50 iters</option>
                      <option value={100}>Latest 100 iters</option>
                      <option value={0}>All time</option>
                    </select>
                  </div>
                </div>
              </div>

              <h3 className="metrics-section-title">Training</h3>
              <div className="metrics-grid">
                {/* Score metrics — both series are net-seat-only */}
                <MetricChart
                  title="Score (max vs avg)"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[
                    { key: 'max_score', label: 'best net seat', color: '#c084fc' },
                    { key: 'avg_score', label: 'avg net seat', color: '#22d3ee' },
                  ]}
                />

                {/* Score by Player */}
                <MetricChart
                  title="P1 vs P2 Avg Score"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[
                    { key: 'p1_avg', label: 'P1 Score', color: '#3b82f6' },
                    { key: 'p2_avg', label: 'P2 Score', color: '#ef4444' },
                  ]}
                />

                {/* Network Loss Split */}
                <MetricChart
                  title="Policy vs Value Loss"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[
                    { key: 'loss', label: 'total', color: '#64748b' },
                    { key: 'policy_loss', label: 'policy', color: '#f97316' },
                    { key: 'value_loss', label: 'value', color: '#8b5cf6' },
                  ]}
                />

                {/* Value R2 */}
                <MetricChart
                  title="Value R-Squared"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[{ key: 'value_r2', label: 'R2', color: '#10b981' }]}
                />
              </div>

              <h3 className="metrics-section-title">Territory/Expansion</h3>
              <div className="metrics-grid">
                {/* Tempo: cities curve, net seat vs the Greedy anchor */}
                <MetricChart
                  title="Cities by turn"
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'net_cities_t10', label: 'net @t10', color: '#22c55e' },
                    { key: 'net_cities_t20', label: 'net @t20', color: '#15803d' },
                    { key: 'gre_cities_t10', label: 'greedy @t10', color: '#f87171' },
                    { key: 'gre_cities_t20', label: 'greedy @t20', color: '#b91c1c' },
                  ]}
                />

                {/* Tempo: Nth-city milestones. Cities INCLUDE the starting
                    capital, and captured enemy cities count — so this can
                    exceed the village-capture rate below. */}
                <MetricChart
                  title="% of net games reaching Nth city"
                  subtitle="Counts the capital + any city gained by ANY means (neutral village OR captured enemy city). Can exceed the 1st-village rate."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 't2c_2nd_pct', label: '2nd city', color: '#22d3ee' },
                    { key: 't2c_3rd_pct', label: '3rd city', color: '#818cf8' },
                    { key: 't2c_4th_pct', label: '4th city', color: '#c084fc' },
                  ]}
                />

                {/* Tempo: map awareness, net vs Greedy */}
                <MetricChart
                  title="Tiles revealed @t20"
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'net_revealed_t20', label: 'net', color: '#22c55e' },
                    { key: 'gre_revealed_t20', label: 'greedy', color: '#f87171' },
                  ]}
                  refLines={[{ value: 121, label: 'full map (121)' }]}
                />

                {/* First village, split into speed and reliability. The old
                    combined metric charged max_turns to seats that never
                    captured, so "slow" and "never" were one number. */}
                <MetricChart
                  title="1st village — turn (seats that captured)"
                  subtitle="Avg turn of the first NEUTRAL-village capture, among seats that got one. Enemy-city captures don't count."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'villages_t2c_first_cond', label: 'avg turn', color: '#14b8a6' },
                  ]}
                />

                {/* hidden (Jul 2026): redundant with the Nth-city reach chart */}
                {false && <MetricChart
                  title="1st village — % of net seats that captured one"
                  subtitle="Neutral villages only — a seat that reaches city #2 by conquering enemy cities counts above but not here."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'villages_first_pct', label: '% of seats', color: '#6366f1' },
                  ]}
                />}

                {/* Avg moves (steps) / game */}
                <MetricChart
                  title="Avg moves / game"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[{ key: 'avg_steps', label: 'avg moves', color: '#c084fc' }]}
                />

                {/* Avg captures / game */}
                <MetricChart
                  title="Avg captures / game"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[
                    { key: 'avg_cap_capitals', label: 'capitals', color: '#a855f7' },
                    { key: 'avg_cap_cities', label: 'cities', color: '#f59e0b' },
                    { key: 'avg_cap_villages', label: 'villages', color: '#22c55e' },
                    { key: 'avg_cap_ruins', label: 'ruins', color: '#64748b' }
                  ]}
                />
              </div>

              <h3 className="metrics-section-title">Economy</h3>
              <div className="metrics-grid">
                {/* Tempo: income curve, net seat vs the Greedy anchor */}
                <MetricChart
                  title="SPT — net vs Greedy"
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'net_spt_t10', label: 'net @t10', color: '#22c55e' },
                    { key: 'net_spt_t20', label: 'net @t20', color: '#15803d' },
                    { key: 'gre_spt_t10', label: 'greedy @t10', color: '#f87171' },
                    { key: 'gre_spt_t20', label: 'greedy @t20', color: '#b91c1c' },
                  ]}
                />

                {/* SPT decomposed: cities x income-per-city. Distinguishes an
                expansion-pace deficit (low cities) from an income-efficiency
                deficit (low SPT/city) — conflating the two cost a lot of
                debugging time in the Jul 2026 tower investigation. */}
                <MetricChart
                  title="SPT per city — net vs Greedy"
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'net_spt_per_city_t10', label: 'net @t10', color: '#22c55e' },
                    { key: 'net_spt_per_city_t20', label: 'net @t20', color: '#15803d' },
                    { key: 'gre_spt_per_city_t10', label: 'greedy @t10', color: '#f87171' },
                    { key: 'gre_spt_per_city_t20', label: 'greedy @t20', color: '#b91c1c' },
                  ]}
                />

                {/* Economy Trajectory (net seats only since Jul 2026; older
                rows blended both players — greedy included in mixed games) */}
                <MetricChart
                  title="Economy Trajectory (SPT)"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[
                    { key: 'avg_spt_t10', label: 'Turn 10', color: '#f59e0b' },
                    { key: 'avg_spt_t20', label: 'Turn 20', color: '#ec4899' },
                    { key: 'avg_spt_t30', label: 'Turn 30', color: '#8b5cf6' },
                  ]}
                />

                {/* Avg harvests / game */}
                <MetricChart
                  title="Avg harvests / game"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[{ key: 'avg_harvests', label: 'avg harvests', color: '#4ade80' }]}
                />

                {/* Avg research / game */}
                <MetricChart
                  title="Avg research / game"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[{ key: 'avg_research', label: 'avg research', color: '#60a5fa' }]}
                />
              </div>

              <h3 className="metrics-section-title">Military</h3>
              <div className="metrics-grid">
                {/* Unit COUNTS per player-game, vs-Greedy games only — mirror
                seats would drown the greedy series in a different denominator.
                "trained" is Summon only — ruins/conversions/level-up units are
                the separate "granted" series. */}
                <MetricChart
                  title="Unit count — trained vs granted vs lost"
                  subtitle="Vs-Greedy games only (~12–16/iter after anchor decay — noisy). Mirror self-play seats excluded."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'netvg_trained_end', label: 'net trained', color: '#22c55e' },
                    { key: 'netvg_granted_end', label: 'net granted', color: '#86efac' },
                    { key: 'netvg_lost_end', label: 'net lost', color: '#15803d' },
                    { key: 'gre_trained_end', label: 'greedy trained', color: '#f87171' },
                    { key: 'gre_granted_end', label: 'greedy granted', color: '#fca5a5' },
                    { key: 'gre_lost_end', label: 'greedy lost', color: '#b91c1c' },
                  ]}
                />

                {/* Unit WORTH in stars, both series at END of game: value still
                alive vs cumulative value destroyed (a lost giant costs 10, a
                lost warrior 2). */}
                {/* hidden (Jul 2026): unit-worth pair needs a clearer story first */}
                {false && <MetricChart
                  title="Unit worth — held at end vs lost"
                  subtitle="Vs-Greedy games only (~12–16/iter). Mirror seats excluded."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'netvg_army_stars_end', label: 'net held', color: '#22c55e' },
                    { key: 'netvg_stars_lost_end', label: 'net lost', color: '#15803d' },
                    { key: 'gre_army_stars_end', label: 'greedy held', color: '#f87171' },
                    { key: 'gre_stars_lost_end', label: 'greedy lost', color: '#b91c1c' },
                  ]}
                />}

                {/* Unit preservation. >1 = army growing; higher is better. The
                measured gap is survival, not production: unit COUNT per city
                already matches greedy (1.00x at t15), so both sides build at
                the same rate and only one of them keeps what it builds. */}
                {/* hidden (Jul 2026): overlaps the K/D vs Greedy chart */}
                {false && <MetricChart
                  title="Unit preservation (trained / lost)"
                  subtitle="Vs-Greedy games only (~12–16/iter). Mirror seats excluded."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'netvg_trained_per_lost', label: 'net', color: '#22c55e' },
                    { key: 'gre_trained_per_lost', label: 'greedy', color: '#f87171' },
                  ]}
                />}

                {/* Army composition. The greedy line is a target, not a rival —
                with unit count per city already matched, this is purely a
                which-units-do-we-buy gap (~2x at t25, Jul 2026). */}
                {/* hidden (Jul 2026): unit-worth pair needs a clearer story first */}
                {false && <MetricChart
                  title="Unit worth (stars / unit)"
                  subtitle="All net seats incl. mirror games (absolute ratio — low noise). Greedy line is a reference target, not the same games."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'net_unit_worth_t15', label: 'net @t15', color: '#22c55e' },
                    { key: 'net_unit_worth_t25', label: 'net @t25', color: '#15803d' },
                    { key: 'gre_unit_worth_t15', label: 'greedy @t15', color: '#f87171' },
                    { key: 'gre_unit_worth_t25', label: 'greedy @t25', color: '#b91c1c' },
                  ]}
                />}

                {/* hidden (Jul 2026): unclear metric, removed from view */}
                {false && <MetricChart
                  title="Army stars / city"
                  subtitle="All net seats incl. mirror games (absolute ratio — low noise). Greedy line is a reference target, not the same games."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'net_army_per_city_t15', label: 'net @t15', color: '#22c55e' },
                    { key: 'net_army_per_city_t25', label: 'net @t25', color: '#15803d' },
                    { key: 'gre_army_per_city_t15', label: 'greedy @t15', color: '#f87171' },
                    { key: 'gre_army_per_city_t25', label: 'greedy @t25', color: '#b91c1c' },
                  ]}
                />}

                {/* Enemy units destroyed per player-game, from TribeState::kills
                (conversions are not kills). Vs-Greedy games only: pooled over
                mirror games this chart is pinned symmetric (every net kill is
                another net seat's death) and cannot show combat progress. */}
                <MetricChart
                  title="Avg kills / game"
                  subtitle="Vs-Greedy games only (~12–16/iter after anchor decay — noisy). Mirror games pin kills = losses by construction."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'netvg_kills_end', label: 'net', color: '#22c55e' },
                    { key: 'gre_kills_end', label: 'greedy', color: '#f87171' },
                  ]}
                />

                {/* Kills per unit lost, both sides from the SAME vs-Greedy
                games — the honest K/D trend. */}
                <MetricChart
                  title="K/D vs Greedy (kills / lost)"
                  subtitle="Vs-Greedy games only (~12–16/iter). >1 = net destroys more than it loses."
                  data={windowSize > 0 ? combinedRows.slice(-windowSize) : combinedRows}
                  series={[
                    { key: 'netvg_kd', label: 'net', color: '#22c55e' },
                    { key: 'gre_kd', label: 'greedy', color: '#f87171' },
                  ]}
                />

                {/* Avg attacks / game */}
                <MetricChart
                  title="Avg attacks / game"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[{ key: 'avg_attacks', label: 'avg attacks', color: '#fb923c' }]}
                />

                {/* Abilities */}
                <MetricChart
                  title="Avg abilities / game"
                  data={windowSize > 0 ? runMetrics.slice(-windowSize) : runMetrics}
                  series={[{ key: 'avg_ability', label: 'avg abilities', color: '#a78bfa' }]}
                />
              </div>
            </section>
          } />

          <Route path="/mcts" element={
            <section className="chart-grid">
              <div className="card" style={{ gridColumn: 'span 3' }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
                  <h2 className="card-title" style={{ margin: 0 }}>Gumbel Search Analysis</h2>
                  <div style={{ display: 'flex', gap: '8px' }}>
                    <button
                      onClick={async () => {
                        try {
                          const res = await fetch('http://localhost:3000/reset', { method: 'POST' });
                          if (res.ok) {
                            const data = await res.json();
                            setGameState(data);
                          }
                        } catch (err) {
                          console.error(err);
                        }
                      }}
                      className="cyber-button"
                      style={{ padding: '6px 12px', fontSize: '0.85rem', borderColor: 'var(--neon-orange)', color: 'var(--neon-orange)', boxShadow: '0 0 10px rgba(255, 165, 0, 0.2) inset' }}
                      disabled={!!error}
                    >
                      Reset Simulation State
                    </button>
                    <button
                      onClick={triggerAutostep}
                      className="cyber-button"
                      style={{ padding: '6px 12px', fontSize: '0.85rem' }}
                      disabled={!!error}
                    >
                      Run Sandbox Simulation
                    </button>
                  </div>
                </div>

                {!gameState?.mctsAnalysis ? (
                  <div style={{ color: 'var(--text-muted)', padding: '20px', display: 'flex', alignItems: 'center', gap: '8px' }}>
                    <div className="pulse-indicator"></div> Awaiting first simulation step...
                  </div>
                ) : (
                  <div style={{ padding: '20px', display: 'flex', flexDirection: 'column', gap: '24px' }}>
                    <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px' }}>
                      <div style={{ background: 'rgba(0,0,0,0.3)', padding: '16px', borderRadius: '4px', border: '1px solid var(--border-subtle)' }}>
                        <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginBottom: '8px', textTransform: 'uppercase' }}>Total Iterations</div>
                        <div style={{ fontSize: '1.5rem', color: 'var(--neon-cyan)', fontFamily: 'var(--font-mono)' }}>
                          {gameState.mctsAnalysis.total_iterations}
                        </div>
                      </div>

                      <div style={{ background: 'rgba(0,0,0,0.3)', padding: '16px', borderRadius: '4px', border: '1px solid var(--border-subtle)' }}>
                        <div style={{ fontSize: '0.85rem', color: 'var(--text-muted)', marginBottom: '8px', textTransform: 'uppercase' }}>Principal Variation (PV)</div>
                        <div style={{ fontSize: '0.9rem', color: 'var(--text-main)', fontFamily: 'var(--font-mono)', lineHeight: '1.5' }}>
                          {(gameState.mctsAnalysis.principal_variation?.length ?? 0) > 0
                            ? gameState.mctsAnalysis.principal_variation!.join(' → ')
                            : 'No PV available'
                          }
                        </div>
                      </div>
                    </div>

                    <div>
                      <h3 style={{ fontSize: '1rem', color: 'var(--text-main)', marginBottom: '12px', borderBottom: '1px solid var(--border-subtle)', paddingBottom: '8px' }}>Top Move Evaluations</h3>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
                        {gameState.mctsAnalysis.evaluations?.slice(0, 10).map((evalItem: any, idx: number) => (
                          <div key={idx} style={{
                            display: 'grid',
                            gridTemplateColumns: '1fr 100px 100px',
                            gap: '16px',
                            background: 'rgba(0,240,255,0.05)',
                            padding: '12px',
                            borderRadius: '4px',
                            borderLeft: `2px solid ${idx === 0 ? 'var(--neon-cyan)' : 'var(--border-subtle)'}`
                          }}>
                            <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.9rem' }}>
                              <span style={{ color: idx === 0 ? 'var(--neon-cyan)' : 'var(--text-main)' }}>{evalItem.description}</span>
                            </div>
                            <div style={{ textAlign: 'right', fontSize: '0.85rem' }}>
                              <span style={{ color: 'var(--text-muted)' }}>VISITS:</span>
                              <div style={{ fontFamily: 'var(--font-mono)', color: 'var(--text-main)' }}>{evalItem.visits}</div>
                            </div>
                            <div style={{ textAlign: 'right', fontSize: '0.85rem' }}>
                              <span style={{ color: 'var(--text-muted)' }}>WIN RATE:</span>
                              <div style={{ fontFamily: 'var(--font-mono)', color: 'var(--neon-purple)' }}>{(evalItem.win_rate * 100).toFixed(1)}%</div>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            </section>
          } />

          <Route path="/settings" element={
            <section className="chart-grid">
              <div className="card" style={{ gridColumn: 'span 2' }}>
                <h2 className="card-title" style={{ fontSize: '1.2rem', marginBottom: '24px' }}>System & Hardware</h2>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Available Parallelism (CPU Cores)</span>
                    <span className="setting-value">{cores} / 16</span>
                  </div>
                  <input
                    type="range"
                    min="1"
                    max="16"
                    value={cores}
                    disabled={!!error}
                    onChange={async (e) => {
                      const val = parseInt(e.target.value);
                      setCores(val);
                      await updateConfig({ cores: val });
                    }}
                    className="cyber-slider"
                  />

                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: '16px', marginTop: '16px' }}>
                    <div style={{ background: 'rgba(0,0,0,0.3)', padding: '16px', borderRadius: '4px', border: '1px solid var(--border-subtle)' }}>
                      <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '8px', fontFamily: 'var(--font-mono)' }}>LIVE CPU LOAD (PER CORE)</div>
                      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(16, 1fr)', gap: '2px', height: '40px' }}>
                        {cpuUsage.length > 0 ? cpuUsage.slice(1).map((usage, i) => (
                          <div key={i} style={{
                            height: '100%',
                            background: 'rgba(255, 255, 255, 0.05)',
                            display: 'flex',
                            alignItems: 'flex-end',
                            borderRadius: '2px',
                            overflow: 'hidden'
                          }} title={`Core ${i}: ${usage.toFixed(1)}%`}>
                            <div style={{
                              width: '100%',
                              height: `${usage}%`,
                              background: usage > 90 ? '#ef4444' : usage > 60 ? '#f59e0b' : 'var(--neon-cyan)',
                              transition: 'height 0.2s ease, background 0.2s ease'
                            }}></div>
                          </div>
                        )) : <span style={{ color: 'var(--text-muted)' }}>Loading...</span>}
                      </div>
                    </div>

                    <div style={{ background: 'rgba(0,0,0,0.3)', padding: '16px', borderRadius: '4px', border: '1px solid var(--border-subtle)' }}>
                      <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', marginBottom: '8px', fontFamily: 'var(--font-mono)' }}>ACTUAL THROUGHPUT</div>
                      <div style={{ color: 'var(--neon-cyan)', fontSize: '1.5rem', fontFamily: 'var(--font-mono)' }}>
                        {trainStatus?.isRunning ? `${gamesPerMinute.toFixed(1)}` : '0.0'} <span style={{ fontSize: '0.85rem', color: 'var(--text-muted)' }}>GAMES/MIN</span>
                      </div>
                      <div style={{ color: 'var(--text-muted)', fontSize: '0.75rem', marginTop: '4px' }}>
                        Optimize for throughput, not CPU load.
                      </div>
                    </div>
                  </div>

                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    Hardware limits may still forcibly cap this value at runtime based on OS quotas.
                  </div>
                </div>
              </div>

              <div className="card" style={{ gridColumn: 'span 2' }}>
                <h2 className="card-title" style={{ fontSize: '1.2rem', marginBottom: '24px' }}>Training Hyperparameters</h2>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Training Loop Iterations</span>
                    <span className="setting-value">{iterations}</span>
                  </div>
                  <input
                    type="range"
                    min="100"
                    max="10000"
                    step="100"
                    value={iterations}
                    disabled={!!error}
                    onChange={async (e) => {
                      const val = parseInt(e.target.value);
                      setIterations(val);
                      await updateConfig({ iterations: val });
                    }}
                    className="cyber-slider"
                  />
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    Number of epochs before the training script completes.
                  </div>
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Learning Rate</span>
                    <span className="setting-value">{learningRate}</span>
                  </div>
                  <input
                    type="range"
                    min="0.0001"
                    max="0.1"
                    step="0.0001"
                    value={learningRate}
                    disabled={!!error}
                    onChange={async (e) => {
                      const val = parseFloat(e.target.value);
                      setLearningRate(val);
                      await updateConfig({ learningRate: val });
                    }}
                    className="cyber-slider"
                  />
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    Step size for neural network weight updates.
                  </div>
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Gumbel Simulations</span>
                    <span className="setting-value">{mctsIters}</span>
                  </div>
                  <input
                    type="range"
                    min="50"
                    max="2000"
                    step="50"
                    value={mctsIters}
                    disabled={!!error}
                    onChange={async (e) => {
                      const val = parseInt(e.target.value);
                      setMctsIters(val);
                      await updateConfig({ mctsIters: val });
                    }}
                    className="cyber-slider"
                  />
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    Number of Gumbel MuZero simulations per move.
                  </div>
                </div>
              </div>

              <div className="card" style={{ gridColumn: 'span 2' }}>
                <h2 className="card-title" style={{ fontSize: '1.2rem', marginBottom: '24px', color: 'var(--neon-purple)' }}>Advanced Training Configuration</h2>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Resume from Checkpoint</span>
                    <input type="checkbox" checked={resume} disabled={!!error} onChange={async (e) => {
                      setResume(e.target.checked);
                      await updateConfig({ resume: e.target.checked });
                    }} />
                  </div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    If checked, passes --resume to continue from the latest checkpoint instead of starting a new run.
                  </div>
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Reward Shaping (Action-Value scaling)</span>
                    <input type="checkbox" checked={rewardShaping} disabled={!!error} onChange={async (e) => {
                      setRewardShaping(e.target.checked);
                      await updateConfig({ rewardShaping: e.target.checked });
                    }} />
                  </div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    If checked, passes -r for reward shaping.
                  </div>
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Parallel Games per Iteration</span>
                    <span className="setting-value">{gamesPerIter}</span>
                  </div>
                  <input type="range" min="8" max="256" step="8" value={gamesPerIter} disabled={!!error} onChange={async (e) => {
                    const val = parseInt(e.target.value);
                    setGamesPerIter(val);
                    await updateConfig({ gamesPerIter: val });
                  }} className="cyber-slider" />
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Network Epochs per Iteration</span>
                    <span className="setting-value">{epochs}</span>
                  </div>
                  <input type="range" min="1" max="10" step="1" value={epochs} disabled={!!error} onChange={async (e) => {
                    const val = parseInt(e.target.value);
                    setEpochs(val);
                    await updateConfig({ epochs: val });
                  }} className="cyber-slider" />
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Train Chunk Files (TRAIN_CHUNK_FILES)</span>
                    <span className="setting-value">{trainChunkFiles}</span>
                  </div>
                  <input type="range" min="1" max="10" step="1" value={trainChunkFiles} disabled={!!error} onChange={async (e) => {
                    const val = parseInt(e.target.value);
                    setTrainChunkFiles(val);
                    await updateConfig({ trainChunkFiles: val });
                  }} className="cyber-slider" />
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Value Trust Ramp Iters (VALUE_TRUST_RAMP_ITERS)</span>
                    <span className="setting-value">{valueTrustRampIters}</span>
                  </div>
                  <input type="range" min="0" max="200" step="10" value={valueTrustRampIters} disabled={!!error} onChange={async (e) => {
                    const val = parseInt(e.target.value);
                    setValueTrustRampIters(val);
                    await updateConfig({ valueTrustRampIters: val });
                  }} className="cyber-slider" />
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Detach Value Trunk (DETACH_VALUE_TRUNK)</span>
                    <span className="setting-value">{detachValueTrunk}</span>
                  </div>
                  <input type="range" min="0" max="1" step="1" value={detachValueTrunk} disabled={!!error} onChange={async (e) => {
                    const val = parseInt(e.target.value);
                    setDetachValueTrunk(val);
                    await updateConfig({ detachValueTrunk: val });
                  }} className="cyber-slider" />
                </div>
              </div>

              <div className="card" style={{ gridColumn: 'span 2' }}>
                <h2 className="card-title" style={{ fontSize: '1.2rem', marginBottom: '24px' }}>Game & Simulation</h2>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Game Mode</span>
                    <span className="setting-value">{getModeName(gamemode)}</span>
                  </div>
                  <div style={{ display: 'flex', gap: '8px', marginTop: '12px' }}>
                    {[1, 2].map(mode => {
                      const isActive = gamemode === mode;
                      return (
                        <button
                          key={mode}
                          disabled={!!error}
                          onClick={async () => {
                            setGamemode(mode);
                            await updateConfig({ gamemode: mode });
                          }}
                          style={{
                            background: isActive ? 'rgba(0, 240, 255, 0.2)' : 'rgba(0,0,0,0.5)',
                            border: `1px solid ${isActive ? 'var(--neon-cyan)' : 'var(--border-subtle)'}`,
                            color: isActive ? 'var(--neon-cyan)' : 'var(--text-muted)',
                            padding: '6px 12px',
                            borderRadius: '4px',
                            cursor: 'pointer',
                            fontFamily: 'var(--font-mono)',
                            fontSize: '0.9rem',
                            textTransform: 'uppercase',
                            transition: 'all 0.2s',
                            boxShadow: isActive ? '0 0 10px rgba(0,240,255,0.2) inset' : 'none'
                          }}
                        >
                          {getModeName(mode)}
                        </button>
                      );
                    })}
                  </div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    Select the active rule set (Perfection = 30 turns, Domination = eliminate all).
                  </div>
                </div>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>1v1 Self-Play Active Tribes Pool</span>
                    <span className="setting-value" style={{ fontSize: '1rem' }}>{tribes.length} SELECTED</span>
                  </div>
                  <div style={{ display: 'flex', gap: '8px', flexWrap: 'wrap', marginTop: '12px' }}>
                    {['Imperius', 'Bardur', 'Oumaji', 'Kickoo', 'XinXi', 'Zebasi', 'AiMo', 'Vengir', 'Quetzali', 'Hoodrick', 'Yadakk'].map(tribe => {
                      const count = tribes.filter(t => t === tribe).length;
                      const isActive = count > 0;
                      return (
                        <button
                          key={tribe}
                          disabled={!!error}
                          onClick={async () => {
                            let newTribes;
                            if (isActive) {
                              newTribes = tribes.filter(t => t !== tribe);
                              if (newTribes.length === 1) {
                                newTribes = [newTribes[0], newTribes[0]]; // duplicate remaining to hit min 2
                              } else if (newTribes.length === 0) {
                                newTribes = [tribe, tribe]; // fallback to what they just clicked
                              }
                            } else {
                              const unique = new Set(tribes);
                              if (tribes.length === 2 && unique.size === 1) {
                                // If it's currently a forced duplicate (e.g. ['Imperius', 'Imperius']), replace one
                                newTribes = [tribes[0], tribe];
                              } else {
                                newTribes = [...tribes, tribe];
                              }
                            }
                            setTribes(newTribes);
                            await updateConfig({ tribes: newTribes });
                          }}
                          style={{
                            background: isActive ? 'rgba(0, 240, 255, 0.2)' : 'rgba(0,0,0,0.5)',
                            border: `1px solid ${isActive ? 'var(--neon-cyan)' : 'var(--border-subtle)'}`,
                            color: isActive ? 'var(--neon-cyan)' : 'var(--text-muted)',
                            padding: '6px 12px',
                            borderRadius: '4px',
                            cursor: 'pointer',
                            fontFamily: 'var(--font-mono)',
                            fontSize: '0.9rem',
                            textTransform: 'uppercase',
                            transition: 'all 0.2s',
                            boxShadow: isActive ? '0 0 10px rgba(0,240,255,0.2) inset' : 'none',
                            display: 'flex',
                            alignItems: 'center',
                            gap: '6px'
                          }}
                        >
                          {tribe}
                          {count > 1 && (
                            <span style={{
                              background: 'var(--neon-cyan)',
                              color: '#000',
                              padding: '2px 6px',
                              borderRadius: '12px',
                              fontSize: '0.75rem',
                              fontWeight: 'bold'
                            }}>
                              x{count}
                            </span>
                          )}
                        </button>
                      );
                    })}
                  </div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    Select the tribes available during 1v1 self-play league generation.
                  </div>
                </div>
              </div>

              <div className="card" style={{ gridColumn: 'span 2' }}>
                <h2 className="card-title" style={{ fontSize: '1.2rem', marginBottom: '24px' }}>Milestones & Rewards</h2>

                <div className="setting-row">
                  <div className="setting-label">
                    <span>Training Milestones</span>
                    <span className="setting-value" style={{ fontSize: '1rem' }}>{milestones.length} SET</span>
                  </div>
                  <div style={{ marginTop: '12px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
                    {milestones.sort((a, b) => a.targetIter - b.targetIter).map(m => (
                      <div key={m.id} style={{ display: 'flex', gap: '16px', alignItems: 'center', background: 'rgba(0,0,0,0.4)', padding: '12px', borderRadius: '4px', border: '1px solid var(--border-subtle)' }}>
                        <div style={{ flex: 1 }}>
                          <div style={{ color: 'var(--neon-cyan)', fontFamily: 'var(--font-mono)', fontWeight: 'bold', textShadow: '0 0 5px var(--neon-cyan)' }}>ITERATION {m.targetIter}</div>
                          <div style={{ color: 'var(--text-main)', fontSize: '1rem' }}>{m.message}</div>
                        </div>
                        <button
                          className="cyber-button"
                          disabled={!!error}
                          style={{ padding: '6px 12px', borderColor: 'var(--neon-red)', color: 'var(--neon-red)', boxShadow: '0 0 10px rgba(255,42,42,0.2) inset' }}
                          onClick={async () => {
                            const newM = milestones.filter(x => x.id !== m.id);
                            setMilestones(newM);
                            await updateConfig({ milestones: newM });
                          }}
                        >Remove</button>
                      </div>
                    ))}
                    <div style={{ display: 'flex', gap: '8px', marginTop: '8px' }}>
                      <input id="new-m-iter" type="number" placeholder="Target Iter" className="cyber-input no-spinners" style={{ width: '120px' }} disabled={!!error} />
                      <input id="new-m-msg" type="text" placeholder="Reward Message (e.g. Early Phase Complete)" className="cyber-input" style={{ flex: 1 }} disabled={!!error} />
                      <button
                        className="cyber-button purple"
                        disabled={!!error}
                        onClick={async () => {
                          const iter = parseInt((document.getElementById('new-m-iter') as HTMLInputElement).value);
                          const msg = (document.getElementById('new-m-msg') as HTMLInputElement).value;
                          if (iter && msg) {
                            const newM = [...milestones, { id: Math.random().toString(36).slice(2), targetIter: iter, message: msg }];
                            setMilestones(newM);
                            await updateConfig({ milestones: newM });
                            (document.getElementById('new-m-iter') as HTMLInputElement).value = '';
                            (document.getElementById('new-m-msg') as HTMLInputElement).value = '';
                          }
                        }}
                      >Add</button>
                    </div>
                  </div>
                  <div style={{ color: 'var(--text-muted)', fontSize: '0.85rem', fontFamily: 'var(--font-sans)', marginTop: '8px' }}>
                    Define custom milestones to receive notifications and visual rewards during long training sessions.
                  </div>
                </div>
              </div>
            </section>
          } />
          <Route path="/elo-ladder" element={<EloLadderPage />} />
          <Route path="/simulator" element={
            <div style={{ width: '100%', height: 'calc(100vh - 120px)', border: '1px solid var(--border-subtle)', borderRadius: '8px', overflow: 'hidden', marginTop: '20px', background: '#000' }}>
              <iframe src="/simulator/index.html" style={{ width: '100%', height: '100%', border: 'none' }} title="Polyfish Simulator" />
            </div>
          } />
          <Route path="/legacy-training" element={
            <div style={{ width: '100%', height: 'calc(100vh - 120px)', border: '1px solid var(--border-subtle)', borderRadius: '8px', overflow: 'hidden', marginTop: '20px', background: '#0f1419' }}>
              <iframe src="/simulator/training.html" style={{ width: '100%', height: '100%', border: 'none' }} title="Legacy Training Dashboard" />
            </div>
          } />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
    </div>
  );
}

export default App;
