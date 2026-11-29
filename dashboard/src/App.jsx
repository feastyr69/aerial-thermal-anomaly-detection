import { useEffect, useRef, useState } from 'react'
import './App.css'

const API_URL = import.meta.env.VITE_API_URL || ''
const HEADER_END = new Uint8Array([13, 10, 13, 10])

function findBytes(buffer, target) {
  outer: for (let start = 0; start <= buffer.length - target.length; start += 1) {
    for (let offset = 0; offset < target.length; offset += 1) {
      if (buffer[start + offset] !== target[offset]) continue outer
    }
    return start
  }
  return -1
}

function appendBytes(left, right) {
  const joined = new Uint8Array(left.length + right.length)
  joined.set(left)
  joined.set(right, left.length)
  return joined
}

async function readLiveFrames(response, onFrame) {
  if (!response.body) throw new Error('The browser cannot read the inference stream.')

  const reader = response.body.getReader()
  let buffer = new Uint8Array()
  try {
    while (true) {
      const { value, done } = await reader.read()
      if (value?.length) buffer = appendBytes(buffer, value)

      while (true) {
        const headerEnd = findBytes(buffer, HEADER_END)
        if (headerEnd < 0) break

        const headers = new TextDecoder().decode(buffer.subarray(0, headerEnd))
        const contentLength = Number(headers.match(/content-length:\s*(\d+)/i)?.[1])
        if (!Number.isInteger(contentLength) || contentLength < 0) {
          throw new Error('The inference stream returned an invalid frame header.')
        }

        const frameStart = headerEnd + HEADER_END.length
        const frameEnd = frameStart + contentLength
        if (buffer.length < frameEnd + 2) break

        onFrame(buffer.slice(frameStart, frameEnd))
        buffer = buffer.slice(frameEnd + 2)
      }

      if (done) break
    }
  } catch (error) {
    await reader.cancel()
    throw error
  } finally {
    reader.releaseLock()
  }
}

function App() {
  const [videoFile, setVideoFile] = useState(null)
  const [sourceUrl, setSourceUrl] = useState('')
  const [resultUrl, setResultUrl] = useState('')
  const [liveFrameUrl, setLiveFrameUrl] = useState('')
  const [frameCount, setFrameCount] = useState(0)
  const [confidence, setConfidence] = useState(0.25)
  const [processing, setProcessing] = useState(false)
  const [error, setError] = useState('')
  const [apiStatus, setApiStatus] = useState('checking')
  const [apiMessage, setApiMessage] = useState('Checking inference API…')
  const liveFrameUrlRef = useRef('')

  function showLiveFrame(frameBytes) {
    const nextUrl = URL.createObjectURL(new Blob([frameBytes], { type: 'image/jpeg' }))
    if (liveFrameUrlRef.current) URL.revokeObjectURL(liveFrameUrlRef.current)
    liveFrameUrlRef.current = nextUrl
    setLiveFrameUrl(nextUrl)
    setFrameCount((count) => count + 1)
  }

  function clearLiveFrame() {
    if (liveFrameUrlRef.current) URL.revokeObjectURL(liveFrameUrlRef.current)
    liveFrameUrlRef.current = ''
    setLiveFrameUrl('')
  }

  useEffect(() => () => {
    if (liveFrameUrlRef.current) URL.revokeObjectURL(liveFrameUrlRef.current)
  }, [])

  useEffect(() => {
    let active = true

    async function checkApi() {
      if (processing) return
      try {
        const response = await fetch(`${API_URL}/api/health`)
        const health = await response.json()
        if (!response.ok || health.status !== 'ready') {
          throw new Error(health.detail || 'The model did not load. Check the API terminal and weights file.')
        }
        if (active) {
          setApiStatus('ready')
          setApiMessage('Model loaded and ready')
        }
      } catch (healthError) {
        if (active) {
          setApiStatus('offline')
          setApiMessage(healthError.message === 'Failed to fetch'
            ? 'Cannot reach the inference API. Confirm it is running, then restart the dashboard dev server.'
            : healthError.message)
        }
      }
    }

    checkApi()
    if (processing) return () => {
      active = false
    }

    const timer = window.setInterval(checkApi, 5000)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [processing])

  useEffect(() => {
    if (!videoFile) {
      setSourceUrl('')
      return undefined
    }

    const url = URL.createObjectURL(videoFile)
    setSourceUrl(url)
    return () => URL.revokeObjectURL(url)
  }, [videoFile])

  useEffect(() => () => {
    if (resultUrl) URL.revokeObjectURL(resultUrl)
  }, [resultUrl])

  function selectVideo(event) {
    setVideoFile(event.target.files?.[0] ?? null)
    setResultUrl('')
    clearLiveFrame()
    setFrameCount(0)
    setError('')
  }

  async function runInference(event) {
    event.preventDefault()
    if (!videoFile || processing || apiStatus !== 'ready') return

    setProcessing(true)
    setError('')
    setResultUrl('')
    clearLiveFrame()
    setFrameCount(0)

    const form = new FormData()
    form.append('video', videoFile)
    form.append('confidence', String(confidence))

    try {
      const response = await fetch(`${API_URL}/api/infer`, { method: 'POST', body: form })
      if (!response.ok) {
        let message = `Inference failed (${response.status})`
        try {
          const payload = await response.json()
          message = payload.detail || message
        } catch {
          // Keep the status message if the server did not return JSON.
        }
        throw new Error(message)
      }

      const inferenceId = response.headers.get('X-Inference-ID')
      if (!inferenceId) throw new Error('The inference API did not return an inference ID.')

      await readLiveFrames(response, showLiveFrame)

      const resultResponse = await fetch(`${API_URL}/api/infer/${inferenceId}/result`)
      if (!resultResponse.ok) {
        let message = `Could not load the completed result (${resultResponse.status})`
        try {
          const payload = await resultResponse.json()
          message = payload.detail || message
        } catch {
          // Keep the status message if the server did not return JSON.
        }
        throw new Error(message)
      }

      const resultBlob = await resultResponse.blob()
      setResultUrl(URL.createObjectURL(resultBlob))
      clearLiveFrame()
    } catch (requestError) {
      setError(requestError.message || 'Could not reach the inference API.')
    } finally {
      setProcessing(false)
    }
  }

  return (
    <main className="facility-app" id="top">
      <aside className="sidebar">
        <a className="brand" href="#top" aria-label="Border facility dashboard home">
          <span className="brand-mark" aria-hidden="true"><ShieldIcon /></span>
          <span className="brand-copy"><strong>FIELD<span>GUARD</span></strong><small>BORDER FACILITY</small></span>
        </a>
        <div className="sidebar-rule" />
        <p className="nav-caption">OPERATIONS</p>
        <nav className="facility-nav" aria-label="Facility sections">
          <a className="nav-item active" href="#facility"><NavIcon kind="overview" />Facility overview</a>
          <a className="nav-item" href="#video-review"><NavIcon kind="video" />Video review</a>
          <span className="nav-item disabled" aria-disabled="true"><NavIcon kind="camera" />Surveillance <small>SOON</small></span>
          <span className="nav-item disabled" aria-disabled="true"><NavIcon kind="alert" />Incident log <small>SOON</small></span>
          <span className="nav-item disabled" aria-disabled="true"><NavIcon kind="route" />Patrol coordination <small>SOON</small></span>
        </nav>
        <div className="sidebar-bottom"><span className="demo-mark" />Local review console<small>Facility services not connected</small></div>
      </aside>

      <div className="workspace">
        <header className="topbar">
          <div><span className="topbar-kicker">BORDER FACILITY</span><strong>Operations desk</strong></div>
          <div className={`system-state state-${apiStatus}`}><span className="state-dot" />{apiStatus === 'ready' ? 'VIDEO REVIEW AVAILABLE' : apiStatus === 'checking' ? 'CHECKING VIDEO REVIEW' : 'VIDEO REVIEW UNAVAILABLE'}</div>
        </header>

        <section className="welcome" id="facility">
          <div><p className="eyebrow">DUTY CONSOLE <span>/</span> FACILITY OVERVIEW</p><h1>Good day, <em>operator.</em></h1><p className="welcome-copy">A unified workspace for reviewing border surveillance footage and facility activity.</p></div>
          <div className="console-badge"><ShieldIcon /><span>LOCAL CONSOLE<small>Not connected to field sensors</small></span></div>
        </section>

        {apiStatus !== 'ready' && <div className={`api-banner api-${apiStatus}`} role="status">{apiMessage}</div>}

        <section className="facility-cards" aria-label="Facility functions coming soon">
          <ComingSoonCard title="Sector coverage" icon="overview" copy="Sector map and coverage status will appear here." />
          <ComingSoonCard title="Camera network" icon="camera" copy="Connected surveillance feeds will appear here." />
          <ComingSoonCard title="Incident log" icon="alert" copy="Reviewed events and response notes will appear here." />
          <ComingSoonCard title="Patrol coordination" icon="route" copy="Patrol assignments and team status will appear here." />
        </section>

        <section className="video-workspace" id="video-review">
          <div className="section-heading"><div><p className="eyebrow">AVAILABLE NOW</p><h2>Video review</h2><p>Upload recorded thermal footage to inspect detected people and vehicles.</p></div><span className="availability"><i />READY FOR REVIEW</span></div>
          <form className="control-panel" onSubmit={runInference}>
            <label className="file-picker">
              <input type="file" accept="video/*,.mkv,.avi,.mov,.mp4,.webm" onChange={selectVideo} disabled={processing} />
              <span className="upload-icon" aria-hidden="true">↑</span>
              <span className="file-copy"><strong>{videoFile ? videoFile.name : 'Select a patrol video'}</strong><small>{videoFile ? `${(videoFile.size / (1024 * 1024)).toFixed(1)} MB · ready for review` : 'Choose an MP4, MOV, AVI, MKV, or WebM file'}</small></span>
              <span className="browse-button">Browse files</span>
            </label>
            <div className="run-controls">
              <label className="confidence-control" htmlFor="confidence"><span>DETECTION SENSITIVITY <strong>{confidence.toFixed(2)}</strong></span><input id="confidence" type="range" min="0.05" max="0.85" step="0.05" value={confidence} onChange={(event) => setConfidence(Number(event.target.value))} disabled={processing} /></label>
              <button className="run-button" type="submit" disabled={!videoFile || processing || apiStatus !== 'ready'}>{processing ? <><span className="spinner" /> Reviewing footage</> : apiStatus !== 'ready' ? <>Unavailable</> : <>Review video <span aria-hidden="true">→</span></>}</button>
            </div>
          </form>
          {error && <div className="error-banner" role="alert"><span>!</span>{error}</div>}
          <section className="comparison" aria-label="Uploaded video and detection review">
            <VideoPanel title="UPLOADED FOOTAGE" status={videoFile ? 'READY' : 'WAITING FOR VIDEO'} src={sourceUrl} />
            <VideoPanel title="DETECTION REVIEW" status={resultUrl ? 'REVIEW COMPLETE' : processing ? `ANALYZING · ${frameCount} FRAMES` : liveFrameUrl ? 'LIVE REVIEW' : 'AWAITING FOOTAGE'} src={resultUrl} liveFrameUrl={liveFrameUrl} processing={processing} />
          </section>
        </section>

        <section className="roadmap" aria-label="Planned facility capabilities">
          <div className="roadmap-heading"><div><p className="eyebrow">PLANNED CAPABILITIES</p><h2>Facility tools coming soon</h2></div><span>NOT YET CONNECTED</span></div>
          <div className="roadmap-list"><span>Live drone feeds</span><span>Location-based alerts</span><span>Multi-drone coordination</span><span>Edge operation</span><span>Satellite context</span><span>Activity forecasting</span></div>
        </section>
        <footer className="footer-note"><span>FIELDGUARD · BORDER FACILITY CONSOLE</span><span>Video review supports recorded footage only in this version.</span></footer>
      </div>
    </main>
  )
}

function ComingSoonCard({ title, icon, copy }) {
  return <article className="facility-card"><div className="facility-card-top"><NavIcon kind={icon} /><span>COMING SOON</span></div><h2>{title}</h2><p>{copy}</p><div className="empty-line"><i /><i /><i /></div></article>
}

function ShieldIcon() {
  return <svg viewBox="0 0 24 24" aria-hidden="true"><path d="M12 2.8 20 6v5.2c0 5.1-3.4 8.5-8 10-4.6-1.5-8-4.9-8-10V6l8-3.2Z"/><path d="m8.5 12 2.2 2.2 4.8-4.8"/></svg>
}

function NavIcon({ kind }) {
  const paths = { overview: 'M3 10.5 12 3l9 7.5V21H3z M9 21v-7h6v7', video: 'M4 5h16v14H4z M10 9l5 3-5 3z', camera: 'M3 8h4l2-3h6l2 3h4v11H3z M12 11a3 3 0 1 0 0 6 3 3 0 0 0 0-6', alert: 'M12 3 22 20H2L12 3z M12 9v5 M12 17h.01', route: 'M4 6h5v5H4z M15 13h5v5h-5z M9 8h3a3 3 0 0 1 3 3v2' }
  return <svg className="nav-icon" viewBox="0 0 24 24" aria-hidden="true"><path d={paths[kind]} /></svg>
}

function VideoPanel({ title, status, src, liveFrameUrl = '', processing = false }) {
  return (
    <article className="video-panel">
      <div className="panel-heading">
        <h2>{title}</h2>
        <span className={`panel-status ${src || liveFrameUrl ? 'is-ready' : ''}`}><i />{status}</span>
      </div>
      <div className="video-stage">
        {src ? (
          <video src={src} controls playsInline preload="metadata" />
        ) : liveFrameUrl ? (
          <img className="live-frame" src={liveFrameUrl} alt="Latest annotated video frame" />
        ) : (
          <div className="empty-stage">
            {processing ? <span className="large-spinner" /> : <span className="play-symbol" aria-hidden="true">▶</span>}
            <p>{processing ? 'Running inference on each frame…' : title === 'UPLOADED FOOTAGE' ? 'Select footage to preview it here' : 'Detection results will appear here'}</p>
          </div>
        )}
      </div>
    </article>
  )
}

export default App
