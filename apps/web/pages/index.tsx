import React, { useEffect, useRef, useState } from "react";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "http://localhost:8000";
const WS_BASE = process.env.NEXT_PUBLIC_WS_BASE || (API_BASE.replace(/^http/, "ws") + "/ws");
const DEFAULT_MODEL = process.env.NEXT_PUBLIC_DEFAULT_LLM_MODEL || "ollama:llama3.1";

type Metrics = {
  generated_at?: string;
  steps_count?: number;
  unique_steps?: number;
  error_count?: number;
  tool_error_rate?: number;
  avg_errors_per_step?: number;
  eval_score?: number;
};

type LogEntry = {
  timestamp: string;
  step: string;
  message: string;
};

type Run = {
  id: string;
  startTime: string;
  issueText: string;
  severity?: string;
  model?: string;
  status: 'running' | 'completed' | 'error';
  logs: LogEntry[];
  toolCalls: number;
  duration?: number;
};

export default function DashboardPage() {
  const [running, setRunning] = useState(false);
  const [metrics, setMetrics] = useState<Metrics>({});
  const [runs, setRuns] = useState<Run[]>([]);
  const [expandedRuns, setExpandedRuns] = useState<Set<string>>(new Set());
  const wsRef = useRef<WebSocket | null>(null);
  const [connected, setConnected] = useState(false);

  // Form state
  const [repoUrl, setRepoUrl] = useState("");
  const [issueText, setIssueText] = useState("");
  const [readmePath, setReadmePath] = useState("");
  const [selectedModel, setSelectedModel] = useState(DEFAULT_MODEL);

  // Parse logs into runs
  const parseLogsIntoRuns = (logEntries: LogEntry[]): Run[] => {
    const parsedRuns: Run[] = [];
    let currentRun: Run | null = null;

    logEntries.forEach((entry) => {
      // Detect start of new run
      if (entry.step === "start_orchestration" && entry.message.startsWith("Received issue:")) {
        // Save previous run if exists
        if (currentRun) {
          parsedRuns.push(currentRun);
        }

        // Create new run
        const issueText = entry.message.replace("Received issue: ", "");
        currentRun = {
          id: entry.timestamp,
          startTime: entry.timestamp,
          issueText: issueText,
          status: 'running',
          logs: [entry],
          toolCalls: 0,
        };
      } else if (currentRun) {
        // Add log to current run
        currentRun.logs.push(entry);

        // Extract metadata from logs
        if (entry.message.includes("Issue classified as")) {
          const match = entry.message.match(/classified as (\w+)/);
          if (match) currentRun.severity = match[1];
        }

        if (entry.message.includes("Using LLM model:")) {
          const match = entry.message.match(/model: (.+)/);
          if (match) currentRun.model = match[1];
        }

        if (entry.message.includes("Final total tool calls:")) {
          const match = entry.message.match(/calls: (\d+)/);
          if (match) currentRun.toolCalls = parseInt(match[1]);
        }

        if (entry.message.includes("Created dry-run PR:")) {
          currentRun.status = 'completed';
          // Calculate duration
          const startMs = new Date(currentRun.startTime).getTime();
          const endMs = new Date(entry.timestamp).getTime();
          currentRun.duration = Math.round((endMs - startMs) / 1000); // seconds
        }

        if (entry.message.includes("Error:")) {
          currentRun.status = 'error';
        }
      }
    });

    // Add last run
    if (currentRun) {
      parsedRuns.push(currentRun);
    }

    return parsedRuns.reverse(); // Latest first
  };

  // Start a run
  async function startRun(e?: React.FormEvent) {
    e?.preventDefault();

    if (!repoUrl.trim()) {
      alert("Please enter a GitHub repository URL");
      return;
    }
    if (!issueText.trim()) {
      alert("Please enter issue text");
      return;
    }

    setRunning(true);
    try {
      const payload: any = {
        repo_url: repoUrl.trim(),
        issue_text: issueText.trim(),
        model: selectedModel,
      };

      if (readmePath.trim()) {
        payload.readme_file_path = readmePath.trim();
      }

      const res = await fetch(`${API_BASE}/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw new Error(await res.text());
      const body = await res.json();
      if (body.metrics) setMetrics(body.metrics);
    } catch (err) {
      console.error("Start run failed", err);
      alert("Start failed: " + String(err));
    } finally {
      setRunning(false);
    }
  }

  // HTTP polling fallback
  async function fetchMetrics() {
    try {
      const res = await fetch(`${API_BASE}/metrics`);
      if (!res.ok) return;
      const data = await res.json();
      setMetrics(data);
    } catch (e) {
      // ignore
    }
  }

  async function fetchLogs() {
    try {
      const res = await fetch(`${API_BASE}/logs?tail=500`);
      if (!res.ok) return;
      const data = await res.json();
      if (Array.isArray(data)) {
        const parsedRuns = parseLogsIntoRuns(data);
        setRuns(parsedRuns);
        // Auto-expand latest run
        if (parsedRuns.length > 0) {
          setExpandedRuns(new Set([parsedRuns[0].id]));
        }
      }
    } catch (e) {
      // ignore
    }
  }

  // Initial load
  useEffect(() => {
    fetchMetrics();
    fetchLogs();
  }, []);

  // WebSocket connection
  useEffect(() => {
    if (!WS_BASE) {
      const mi = setInterval(fetchMetrics, 3000);
      const li = setInterval(fetchLogs, 3000);
      fetchMetrics();
      fetchLogs();
      return () => {
        clearInterval(mi);
        clearInterval(li);
      };
    }

    let ws: WebSocket;
    try {
      ws = new WebSocket(WS_BASE);
      wsRef.current = ws;
    } catch (e) {
      console.warn("WebSocket init failed, falling back to polling", e);
      const mi = setInterval(fetchMetrics, 3000);
      const li = setInterval(fetchLogs, 3000);
      fetchMetrics();
      fetchLogs();
      return () => {
        clearInterval(mi);
        clearInterval(li);
      };
    }

    ws.onopen = () => {
      console.info("WS connected");
      setConnected(true);
    };

    ws.onmessage = (ev) => {
      try {
        const data = JSON.parse(ev.data);
        if (data.type === "snapshot") {
          if (data.metrics) setMetrics(data.metrics);
          if (data.log_lines && Array.isArray(data.log_lines)) {
            const parsedRuns = parseLogsIntoRuns(data.log_lines);
            setRuns(parsedRuns);
            if (parsedRuns.length > 0) {
              setExpandedRuns(new Set([parsedRuns[0].id]));
            }
          }
        } else if (data.type === "metrics_update") {
          if (data.metrics) setMetrics(data.metrics);
        } else if (data.type === "log_line" || data.log_line) {
          // Real-time log update - refetch logs to reparse runs
          fetchLogs();
        } else {
          if (data.metrics) setMetrics(data.metrics);
          if (data.log_lines && Array.isArray(data.log_lines)) {
            const parsedRuns = parseLogsIntoRuns(data.log_lines);
            setRuns(parsedRuns);
          }
        }
      } catch (err) {
        console.warn("WS message parse error", err);
      }
    };

    ws.onclose = () => {
      console.info("WS closed");
      setConnected(false);
      const mi = setInterval(fetchMetrics, 3000);
      const li = setInterval(fetchLogs, 3000);
      fetchMetrics();
      fetchLogs();
      setTimeout(() => {
        window.location.reload();
      }, 5000);
    };

    ws.onerror = (e) => {
      console.warn("WS error", e);
    };

    return () => {
      try {
        ws.close();
      } catch (e) { }
      wsRef.current = null;
      setConnected(false);
    };
  }, [WS_BASE]);

  const toggleRun = (runId: string) => {
    setExpandedRuns(prev => {
      const newSet = new Set(prev);
      if (newSet.has(runId)) {
        newSet.delete(runId);
      } else {
        newSet.add(runId);
      }
      return newSet;
    });
  };

  const formatTime = (timestamp: string) => {
    try {
      const date = new Date(timestamp);
      return date.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    } catch {
      return timestamp;
    }
  };

  const formatDuration = (seconds?: number) => {
    if (!seconds) return "—";
    if (seconds < 60) return `${seconds}s`;
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}m ${secs}s`;
  };

  const getSeverityColor = (severity?: string) => {
    switch (severity?.toLowerCase()) {
      case 'low': return 'var(--status-low)';
      case 'medium': return 'var(--status-medium)';
      case 'high': return 'var(--status-high)';
      case 'critical': return 'var(--status-critical)';
      default: return 'var(--text-muted)';
    }
  };

  const getStatusIcon = (status: string) => {
    switch (status) {
      case 'running': return '⟳';
      case 'completed': return '✓';
      case 'error': return '✕';
      default: return '○';
    }
  };

  return (
    <main style={{ minHeight: '100vh', backgroundColor: 'var(--bg-primary)', padding: '2rem' }}>
      <div style={{ maxWidth: '1400px', margin: '0 auto' }}>
        {/* Header */}
        <header style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          marginBottom: '2rem',
          animation: 'fadeIn 0.3s ease-out'
        }}>
          <div>
            <h1 style={{ fontSize: '2rem', fontWeight: '600', marginBottom: '0.25rem' }}>
              Issue Triage Orchestrator
            </h1>
            <div style={{ fontSize: '0.875rem', color: 'var(--text-muted)' }}>
              Backend: {API_BASE}
            </div>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
            <span style={{
              display: 'inline-block',
              width: '0.75rem',
              height: '0.75rem',
              borderRadius: '50%',
              backgroundColor: connected ? 'var(--success)' : 'var(--text-muted)',
              animation: connected ? 'pulse 2s infinite' : 'none'
            }}></span>
            <span style={{ fontSize: '0.875rem', color: 'var(--text-secondary)' }}>
              {connected ? 'Live' : 'Idle'}
            </span>
          </div>
        </header>

        {/* Input Form */}
        <section style={{
          marginBottom: '2rem',
          padding: '1.5rem',
          backgroundColor: 'var(--bg-secondary)',
          borderRadius: '0.5rem',
          border: '1px solid var(--border-default)',
          boxShadow: 'var(--shadow-md)',
          animation: 'fadeIn 0.4s ease-out'
        }}>
          <h2 style={{ fontSize: '1.25rem', fontWeight: '600', marginBottom: '1.5rem' }}>
            Run Issue Triage
          </h2>
          <form onSubmit={startRun} style={{ display: 'flex', flexDirection: 'column', gap: '1.25rem' }}>
            <div>
              <label htmlFor="repo-url" style={{
                display: 'block',
                fontSize: '0.875rem',
                fontWeight: '500',
                color: 'var(--text-secondary)',
                marginBottom: '0.5rem'
              }}>
                GitHub Repository URL <span style={{ color: 'var(--error)' }}>*</span>
              </label>
              <input
                id="repo-url"
                type="text"
                value={repoUrl}
                onChange={(e) => setRepoUrl(e.target.value)}
                placeholder="https://github.com/owner/repo"
                disabled={running}
                required
                style={{
                  width: '100%',
                  padding: '0.75rem',
                  backgroundColor: 'var(--bg-tertiary)',
                  border: '1px solid var(--border-default)',
                  borderRadius: '0.375rem',
                  color: 'var(--text-primary)',
                  fontSize: '0.875rem',
                  outline: 'none',
                  transition: 'border-color var(--transition-base)',
                }}
                onFocus={(e) => e.target.style.borderColor = 'var(--accent)'}
                onBlur={(e) => e.target.style.borderColor = 'var(--border-default)'}
              />
            </div>

            <div>
              <label htmlFor="issue-text" style={{
                display: 'block',
                fontSize: '0.875rem',
                fontWeight: '500',
                color: 'var(--text-secondary)',
                marginBottom: '0.5rem'
              }}>
                Issue Text <span style={{ color: 'var(--error)' }}>*</span>
              </label>
              <textarea
                id="issue-text"
                value={issueText}
                onChange={(e) => setIssueText(e.target.value)}
                placeholder="Describe the issue, error message, or problem..."
                disabled={running}
                rows={5}
                required
                style={{
                  width: '100%',
                  padding: '0.75rem',
                  backgroundColor: 'var(--bg-tertiary)',
                  border: '1px solid var(--border-default)',
                  borderRadius: '0.375rem',
                  color: 'var(--text-primary)',
                  fontSize: '0.875rem',
                  fontFamily: 'JetBrains Mono, monospace',
                  outline: 'none',
                  resize: 'vertical',
                  transition: 'border-color var(--transition-base)',
                }}
                onFocus={(e) => e.target.style.borderColor = 'var(--accent)'}
                onBlur={(e) => e.target.style.borderColor = 'var(--border-default)'}
              />
            </div>

            <div>
              <label htmlFor="readme-path" style={{
                display: 'block',
                fontSize: '0.875rem',
                fontWeight: '500',
                color: 'var(--text-secondary)',
                marginBottom: '0.5rem'
              }}>
                README File Path/URL <span style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>(Optional)</span>
              </label>
              <input
                id="readme-path"
                type="text"
                value={readmePath}
                onChange={(e) => setReadmePath(e.target.value)}
                placeholder="https://github.com/owner/repo/raw/main/README.md or /path/to/README.md"
                disabled={running}
                style={{
                  width: '100%',
                  padding: '0.75rem',
                  backgroundColor: 'var(--bg-tertiary)',
                  border: '1px solid var(--border-default)',
                  borderRadius: '0.375rem',
                  color: 'var(--text-primary)',
                  fontSize: '0.875rem',
                  outline: 'none',
                  transition: 'border-color var(--transition-base)',
                }}
                onFocus={(e) => e.target.style.borderColor = 'var(--accent)'}
                onBlur={(e) => e.target.style.borderColor = 'var(--border-default)'}
              />
              <p style={{ marginTop: '0.5rem', fontSize: '0.75rem', color: 'var(--text-muted)' }}>
                Leave empty to auto-detect from repository
              </p>
            </div>

            <div>
              <label htmlFor="model-select" style={{
                display: 'block',
                fontSize: '0.875rem',
                fontWeight: '500',
                color: 'var(--text-secondary)',
                marginBottom: '0.5rem'
              }}>
                LLM Model
              </label>
              <select
                id="model-select"
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                disabled={running}
                style={{
                  width: '100%',
                  padding: '0.75rem',
                  backgroundColor: 'var(--bg-tertiary)',
                  border: '1px solid var(--border-default)',
                  borderRadius: '0.375rem',
                  color: 'var(--text-primary)',
                  fontSize: '0.875rem',
                  outline: 'none',
                  cursor: 'pointer',
                }}
              >
                <option value="ollama:llama3.1">Llama 3.1 (Ollama - Local) - Default</option>
                <option value="ollama:gpt-oss:120b-cloud">gpt-oss:120b-cloud (Ollama - Local)</option>
                <option value="ollama:llama3.2">Llama 3.2 (Ollama - Local)</option>
                <option value="ollama:mistral">Mistral (Ollama - Local)</option>
                <option value="ollama:qwen2.5">Qwen 2.5 (Ollama - Local)</option>
              </select>
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end' }}>
              <button
                type="submit"
                disabled={running || !repoUrl.trim() || !issueText.trim()}
                style={{
                  padding: '0.75rem 2rem',
                  backgroundColor: running ? 'var(--accent)' : 'var(--bg-elevated)',
                  color: 'var(--text-primary)',
                  border: '1px solid var(--border-strong)',
                  borderRadius: '0.375rem',
                  fontSize: '0.875rem',
                  fontWeight: '500',
                  cursor: running ? 'not-allowed' : 'pointer',
                  opacity: running ? 0.5 : 1,
                  transition: 'all var(--transition-base)',
                }}
                onMouseEnter={(e) => {
                  if (!running) {
                    e.currentTarget.style.backgroundColor = 'var(--accent-hover)';
                    e.currentTarget.style.transform = 'translateY(-1px)';
                  }
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.backgroundColor = running ? 'var(--accent)' : 'var(--bg-elevated)';
                  e.currentTarget.style.transform = 'translateY(0)';
                }}
              >
                {running ? 'Running...' : 'Start Triage'}
              </button>
            </div>
          </form>
        </section>

        {/* Metrics Dashboard */}
        <section style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))',
          gap: '1rem',
          marginBottom: '2rem',
          animation: 'fadeIn 0.5s ease-out'
        }}>
          <div style={{
            padding: '1.5rem',
            backgroundColor: 'var(--bg-secondary)',
            borderRadius: '0.5rem',
            border: '1px solid var(--border-default)',
            boxShadow: 'var(--shadow-sm)',
          }}>
            <h3 style={{ fontSize: '0.875rem', fontWeight: '500', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
              Eval Score
            </h3>
            <div style={{ fontSize: '2.5rem', fontWeight: '300', marginBottom: '0.5rem' }}>
              {metrics.eval_score ?? '—'}
            </div>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              {metrics.generated_at ? new Date(metrics.generated_at).toLocaleString() : '—'}
            </div>
          </div>

          <div style={{
            padding: '1.5rem',
            backgroundColor: 'var(--bg-secondary)',
            borderRadius: '0.5rem',
            border: '1px solid var(--border-default)',
            boxShadow: 'var(--shadow-sm)',
          }}>
            <h3 style={{ fontSize: '0.875rem', fontWeight: '500', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
              Steps
            </h3>
            <div style={{ fontSize: '2.5rem', fontWeight: '300', marginBottom: '0.5rem' }}>
              {metrics.steps_count ?? '—'}
            </div>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              unique: {metrics.unique_steps ?? '—'}
            </div>
          </div>

          <div style={{
            padding: '1.5rem',
            backgroundColor: 'var(--bg-secondary)',
            borderRadius: '0.5rem',
            border: '1px solid var(--border-default)',
            boxShadow: 'var(--shadow-sm)',
          }}>
            <h3 style={{ fontSize: '0.875rem', fontWeight: '500', color: 'var(--text-secondary)', marginBottom: '0.75rem' }}>
              Errors
            </h3>
            <div style={{ fontSize: '2.5rem', fontWeight: '300', marginBottom: '0.5rem' }}>
              {metrics.error_count ?? '—'}
            </div>
            <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)' }}>
              rate: {metrics.tool_error_rate ?? '—'}
            </div>
          </div>
        </section>

        {/* Runs Section */}
        <section style={{ animation: 'fadeIn 0.6s ease-out' }}>
          <h2 style={{ fontSize: '1.5rem', fontWeight: '600', marginBottom: '1.5rem' }}>
            Orchestration Runs
          </h2>

          {runs.length === 0 ? (
            <div style={{
              padding: '3rem',
              textAlign: 'center',
              backgroundColor: 'var(--bg-secondary)',
              borderRadius: '0.5rem',
              border: '1px solid var(--border-default)',
              color: 'var(--text-muted)',
            }}>
              No runs yet. {WS_BASE ? 'Waiting for live updates...' : 'Metrics polling is active.'}
            </div>
          ) : (
            <div style={{ display: 'flex', flexDirection: 'column', gap: '1rem' }}>
              {runs.map((run, index) => {
                const isExpanded = expandedRuns.has(run.id);
                return (
                  <div
                    key={run.id}
                    style={{
                      backgroundColor: 'var(--bg-secondary)',
                      borderRadius: '0.5rem',
                      border: '1px solid var(--border-default)',
                      boxShadow: 'var(--shadow-md)',
                      overflow: 'hidden',
                      animation: `slideDown ${0.3 + index * 0.05}s ease-out`,
                    }}
                  >
                    {/* Run Header */}
                    <div
                      onClick={() => toggleRun(run.id)}
                      style={{
                        padding: '1.25rem',
                        cursor: 'pointer',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        gap: '1rem',
                        transition: 'background-color var(--transition-base)',
                      }}
                      onMouseEnter={(e) => e.currentTarget.style.backgroundColor = 'var(--bg-tertiary)'}
                      onMouseLeave={(e) => e.currentTarget.style.backgroundColor = 'transparent'}
                    >
                      <div style={{ flex: 1, minWidth: 0 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: '0.75rem', marginBottom: '0.5rem' }}>
                          <span style={{ fontSize: '1.25rem' }}>
                            {isExpanded ? '▼' : '▶'}
                          </span>
                          <span style={{ fontSize: '0.875rem', color: 'var(--text-muted)' }}>
                            {formatTime(run.startTime)}
                          </span>
                          {run.severity && (
                            <span style={{
                              padding: '0.25rem 0.75rem',
                              fontSize: '0.75rem',
                              fontWeight: '500',
                              borderRadius: '0.25rem',
                              backgroundColor: 'var(--bg-elevated)',
                              color: getSeverityColor(run.severity),
                              border: `1px solid ${getSeverityColor(run.severity)}`,
                            }}>
                              {run.severity}
                            </span>
                          )}
                          <span style={{
                            padding: '0.25rem 0.75rem',
                            fontSize: '0.75rem',
                            fontWeight: '500',
                            borderRadius: '0.25rem',
                            backgroundColor: 'var(--bg-elevated)',
                            color: 'var(--text-secondary)',
                            animation: run.status === 'running' ? 'pulse 2s infinite' : 'none',
                          }}>
                            {getStatusIcon(run.status)} {run.status}
                          </span>
                        </div>
                        <div style={{
                          fontSize: '0.875rem',
                          color: 'var(--text-primary)',
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                        }}>
                          {run.issueText}
                        </div>
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: '1.5rem', fontSize: '0.875rem', color: 'var(--text-muted)' }}>
                        {run.toolCalls > 0 && (
                          <div>
                            <span style={{ color: 'var(--text-secondary)' }}>{run.toolCalls}</span> tool calls
                          </div>
                        )}
                        {run.duration && (
                          <div>
                            {formatDuration(run.duration)}
                          </div>
                        )}
                      </div>
                    </div>

                    {/* Run Details (Expanded) */}
                    {isExpanded && (
                      <div style={{
                        padding: '1.25rem',
                        borderTop: '1px solid var(--border-default)',
                        backgroundColor: 'var(--bg-tertiary)',
                        animation: 'slideDown 0.2s ease-out',
                      }}>
                        <h4 style={{ fontSize: '0.875rem', fontWeight: '600', marginBottom: '1rem', color: 'var(--text-secondary)' }}>
                          Execution Logs ({run.logs.length} entries)
                        </h4>
                        <div style={{
                          maxHeight: '400px',
                          overflowY: 'auto',
                          backgroundColor: 'var(--bg-primary)',
                          borderRadius: '0.375rem',
                          padding: '1rem',
                          border: '1px solid var(--border-subtle)',
                        }}>
                          {run.logs.map((log, logIndex) => (
                            <div
                              key={logIndex}
                              style={{
                                marginBottom: '0.75rem',
                                paddingBottom: '0.75rem',
                                borderBottom: logIndex < run.logs.length - 1 ? '1px solid var(--border-subtle)' : 'none',
                              }}
                            >
                              <div style={{ display: 'flex', gap: '0.75rem', marginBottom: '0.25rem' }}>
                                <span style={{
                                  fontSize: '0.75rem',
                                  color: 'var(--text-muted)',
                                  fontFamily: 'JetBrains Mono, monospace',
                                }}>
                                  {formatTime(log.timestamp)}
                                </span>
                                <span style={{
                                  fontSize: '0.75rem',
                                  fontWeight: '500',
                                  color: 'var(--accent)',
                                  fontFamily: 'JetBrains Mono, monospace',
                                }}>
                                  {log.step}
                                </span>
                              </div>
                              <div style={{
                                fontSize: '0.8125rem',
                                color: 'var(--text-secondary)',
                                fontFamily: 'JetBrains Mono, monospace',
                                lineHeight: '1.5',
                                wordBreak: 'break-word',
                              }}>
                                {log.message}
                              </div>
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </section>

        <footer style={{ marginTop: '3rem', paddingTop: '1.5rem', borderTop: '1px solid var(--border-subtle)', fontSize: '0.75rem', color: 'var(--text-muted)', textAlign: 'center' }}>
          WebSocket: {WS_BASE || 'not configured (polling fallback)'}
        </footer>
      </div>
    </main>
  );
}