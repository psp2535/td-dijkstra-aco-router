import React, { useState, useEffect, useRef, useMemo } from 'react';
import { MapContainer, TileLayer, Marker, Polyline, Rectangle, useMapEvents, useMap } from 'react-leaflet';
import 'leaflet/dist/leaflet.css';
import { Navigation, Zap, Droplets, Wind, Clock, ChevronRight, Play, Pause, RotateCcw, FastForward } from 'lucide-react';
import axios from 'axios';
import L from 'leaflet';
import ResearchPanel from './ResearchPanel';
import { extractRouteState, averageSpeedKmh, routeTotals } from './routeState';

// Routing area of the backend (api_server.py, /api/compare rejects points
// outside it). Keep the two in step.
const AREA = { latMin: 39.83, latMax: 39.97, lonMin: 116.32, lonMax: 116.48 };
const AREA_BOUNDS = [[AREA.latMin, AREA.lonMin], [AREA.latMax, AREA.lonMax]];
const inArea = (lat, lon) =>
  lat >= AREA.latMin && lat <= AREA.latMax && lon >= AREA.lonMin && lon <= AREA.lonMax;

const formatMinutes = sec => `${Math.round(sec / 60)} min`;

// Fix generic leaflet icon
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon-2x.png',
  iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-icon.png',
  shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.7.1/images/marker-shadow.png',
});

const API_URL = import.meta.env.VITE_API_URL || '';

function MapClickHandler({ onMapClick }) {
  useMapEvents({
    click(e) {
      onMapClick(e.latlng);
    }
  });
  return null;
}

const FitBounds = ({ bounds }) => {
  const map = useMap();
  useEffect(() => {
    if (bounds) {
      // On phones the trip cards sit along the bottom of the map: keep the route above them.
      const narrow = window.matchMedia('(max-width: 820px)').matches;
      const padding = narrow
        ? { paddingTopLeft: [30, 30], paddingBottomRight: [30, 150] }
        : { padding: [50, 50] };
      map.fitBounds(bounds, { ...padding, maxZoom: 15, animate: true, duration: 1 });
    }
  }, [bounds, map]);
  return null;
};

const createNumberedIcon = (number, color, isDimmed) => {
  return L.divIcon({
    className: 'custom-number-icon',
    html: `<div class="marker-pin" style="background-color: ${color}; border-color: ${color}; opacity: ${isDimmed ? 0.4 : 1}; filter: ${isDimmed ? 'grayscale(100%)' : 'none'};">${number}</div>`,
    iconSize: [28, 28],
    iconAnchor: [14, 14]
  });
};

const createLabelIcon = (label, color, isDimmed) => {
  return L.divIcon({
    className: 'custom-label-icon',
    // Zero-size icon at the point; the label is drawn above it (see .marker-label)
    // so that the vehicle marker at the depot does not cover the text.
    html: `<div class="marker-label" style="background-color: ${color}; opacity: ${isDimmed ? 0.4 : 1};">${label}</div>`,
    iconSize: [0, 0],
    iconAnchor: [0, 0]
  });
};

const createVehicleIcon = (color, bearing) => {
  return L.divIcon({
    className: 'vehicle-icon',
    html: `<div class="vehicle-shape" style="
      background-color: ${color}; 
      transform: rotate(${bearing}deg);
      width: 20px; 
      height: 20px; 
      border-radius: 50% 50% 0 0;
      border: 2px solid white; 
      box-shadow: 0 0 15px ${color};
      position: relative;
      transition: transform 0.1s linear;
    ">
      <div style="position: absolute; top: -5px; left: 6px; width: 4px; height: 4px; background: white; border-radius: 50%;"></div>
    </div>`,
    iconSize: [20, 20],
    iconAnchor: [10, 10]
  });
};

const MetricBlock = ({ icon: Icon, label, oldVal, newVal, unit, betterIsLower = true }) => {
  const pct = oldVal === 0 ? 0 : ((newVal - oldVal) / oldVal) * 100;
  const pctDiff = Math.abs(pct).toFixed(1);
  // Differences that round to 0.0% are shown as equal, not as better or worse.
  const isEqual = pctDiff === '0.0';
  const isBetter = betterIsLower ? newVal < oldVal : newVal > oldVal;
  const color = isEqual ? '#94a3b8' : isBetter ? '#10b981' : '#f43f5e';
  const arrow = isEqual ? '=' : (newVal < oldVal ? '↓' : '↑');
  const displayVal = newVal % 1 === 0 ? newVal : newVal.toFixed(2);

  return (
    <div className="metric-block">
      <div className="metric-header">
        <Icon size={16} className="metric-icon" />
        <span className="metric-title">{label}</span>
      </div>
      <div className="metric-values">
        <div className="metric-newval">{displayVal} <span className="unit">{unit}</span></div>
        <div className="metric-diff" style={{ color }}>
          {arrow} {pctDiff}%
        </div>
      </div>
      <div className="metric-oldval">vs {oldVal.toFixed(2)} {unit}</div>
    </div>
  );
};

// Live telemetry of one vehicle. While driving: current road and its speed.
// After arrival: the trip's average speed and total time (a stopped vehicle's
// speed of 0 km/h says nothing about the route).
const TelemetryCard = ({ title, borderColor, titleColor, state, segments, currentTime }) => {
  const durationSec = routeTotals(segments).durationSec;
  const row = { display: 'flex', justifyContent: 'space-between', gap: '8px', marginBottom: '5px' };
  const label = { color: '#94a3b8' };
  const value = { color: 'white' };
  const arrived = state.arrived;
  const progress = durationSec > 0 ? Math.min(100, Math.round((currentTime / durationSec) * 100)) : 100;
  const elapsed = Math.min(currentTime, durationSec);

  return (
    <div className="glass-panel" style={{borderLeft: `4px solid ${borderColor}`, padding: '10px 15px', minWidth: '220px', background: 'rgba(15, 23, 42, 0.85)', backdropFilter: 'blur(8px)'}}>
      <h4 style={{margin: '0 0 10px 0', color: titleColor}}>{title}</h4>
      <div style={row}>
        <span style={label}>Road:</span>
        <strong className="tele-road" style={{...value, maxWidth: '140px', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis'}}>
          {arrived ? 'Back at depot' : (state.currentSegment?.name || 'Unnamed Road')}
        </strong>
      </div>
      <div style={row}>
        <span style={label}>{arrived ? 'Avg. speed:' : 'Speed:'}</span>
        <strong style={value}>
          {Math.round(arrived ? averageSpeedKmh(segments) : state.currentSegment.speed_kmh)} km/h
        </strong>
      </div>
      <div style={row}>
        <span style={label}>{arrived ? 'Trip time:' : 'Elapsed:'}</span>
        <strong style={value}>{arrived ? formatMinutes(durationSec) : `${formatMinutes(elapsed)} / ${formatMinutes(durationSec)}`}</strong>
      </div>
      <div style={{display: 'flex', justifyContent: 'space-between'}}>
        <span style={label}>Progress:</span>
        <strong style={value}>{progress}%</strong>
      </div>
    </div>
  );
};

const AnimatedRoute = ({ segments, color, activeColor, dimColor, currentTime, isActive }) => {
  const state = useMemo(() => extractRouteState(segments, currentTime), [segments, currentTime]);
  
  if (!state || !state.currentCoord || !isActive) return null;
  
  const isFinished = state.arrived;
  
  return (
    <React.Fragment>
      {/* Completed Route */}
      {state.completedCoords.length > 1 && (
        <Polyline 
          positions={state.completedCoords} 
          color={dimColor} 
          weight={4} 
          opacity={0.8}
          lineCap="round"
          lineJoin="round"
        />
      )}
      
      {/* Current Segment (Glow) */}
      {!isFinished && state.currentSegment && (
        <Polyline 
          positions={state.currentSegment.coords} 
          color={color} 
          weight={8} 
          opacity={0.8}
          lineCap="round"
          lineJoin="round"
        />
      )}
      
      {/* Remaining Route */}
      {state.remainingCoords.length > 1 && (
        <Polyline 
          positions={state.remainingCoords} 
          color={color} 
          weight={3} 
          opacity={0.4}
          dashArray="5, 10"
          lineCap="round"
          lineJoin="round"
        />
      )}
      
      {/* Vehicle Marker */}
      <Marker 
        position={state.currentCoord} 
        icon={createVehicleIcon(activeColor, state.bearing)} 
        zIndexOffset={1000} 
      />
    </React.Fragment>
  );
};


function App() {
  const [points, setPoints] = useState([]);
  const [loading, setLoading] = useState(false);
  const [results, setResults] = useState(null);
  const [bounds, setBounds] = useState(null);
  const [notice, setNotice] = useState(null);
  
  // Simulation State
  const [isPlaying, setIsPlaying] = useState(false);
  const [currentTime, setCurrentTime] = useState(0);
  const [playbackSpeed, setPlaybackSpeed] = useState(1);
  const [viewMode, setViewMode] = useState('both'); // 'both', 'old', 'new'
  
  const requestRef = useRef();
  const lastTimeRef = useRef();
  
  const totalDuration = useMemo(() => {
    if (!results) return 0;
    // Same sums that decide when each vehicle has arrived (routeState.js).
    const oldDur = routeTotals(results.old_algo.segments).durationSec;
    const newDur = routeTotals(results.new_algo.segments).durationSec;
    return Math.max(oldDur, newDur);
  }, [results]);

  const animate = timeNow => {
    if (lastTimeRef.current !== undefined) {
      const delta = (timeNow - lastTimeRef.current) / 1000;
      // Standard 60x time lapse (1 minute real-time = 1 second simulation)
      // Cap it so it never goes blindingly fast.
      let speedMultiplier = 60.0; 
      
      // If the route is extremely long (>1 hour), bump it slightly so we don't wait forever, but cap at 120x
      if (totalDuration > 3600) speedMultiplier = 120.0;
      else if (totalDuration > 1800) speedMultiplier = 90.0;

      setCurrentTime(prev => {
         const next = prev + delta * speedMultiplier * playbackSpeed;
         if (next >= totalDuration) {
             setIsPlaying(false);
             return totalDuration;
         }
         return next;
      });
    }
    lastTimeRef.current = timeNow;
    if (isPlaying) {
      requestRef.current = requestAnimationFrame(animate);
    }
  };

  useEffect(() => {
    if (isPlaying) {
      requestRef.current = requestAnimationFrame(animate);
    } else {
      lastTimeRef.current = undefined;
    }
    return () => cancelAnimationFrame(requestRef.current);
  }, [isPlaying, playbackSpeed, totalDuration]);

  const handlePlayPause = () => {
      if (currentTime >= totalDuration) {
          setCurrentTime(0);
      }
      setIsPlaying(!isPlaying);
  }
  
  const handleReset = () => {
    setIsPlaying(false);
    setCurrentTime(0);
    lastTimeRef.current = undefined;
  };
  
  const handleMapClick = (latlng) => {
    if (results || loading) {
      // Points added now would not belong to the routes on the map.
      setNotice('Press Reset to plan a new route.');
      return;
    }
    if (!inArea(latlng.lat, latlng.lng)) {
      setNotice('Place points inside the dashed box (central Beijing): routing works only there.');
      return;
    }
    if (points.length < 10) {
      setNotice(null);
      setPoints([...points, { lat: latlng.lat, lon: latlng.lng }]);
    }
  };

  const handleClear = () => {
    setPoints([]);
    setResults(null);
    setNotice(null);
    handleReset();
  };

  const handleCalculate = async () => {
    if (points.length < 2) return;

    setNotice(null);
    setLoading(true);
    try {
      const depot = points[0];
      const deliveries = points.slice(1);
      
      const res = await axios.post(`${API_URL}/api/compare`, {
        depot,
        deliveries
      });
      
      setResults(res.data);
      
      // Calculate Bounds
      const allCoords = [];
      res.data.old_algo.segments.forEach(s => allCoords.push(...s.coords));
      res.data.new_algo.segments.forEach(s => allCoords.push(...s.coords));
      
      if (allCoords.length > 0) {
          const lats = allCoords.map(c => c[0]);
          const lons = allCoords.map(c => c[1]);
          setBounds([
              [Math.min(...lats), Math.min(...lons)],
              [Math.max(...lats), Math.max(...lons)]
          ]);
      }
      
      handleReset();
      setIsPlaying(true);
      
    } catch (err) {
      if (err.response && err.response.data && err.response.data.detail) {
          alert(err.response.data.detail);
      } else {
          alert("Failed to calculate routes. Ensure backend is running.");
      }
      console.error(err);
    } finally {
      setLoading(false);
    }
  };

  const currentNewState = useMemo(() => results ? extractRouteState(results.new_algo.segments, currentTime) : null, [results, currentTime]);
  const currentOldState = useMemo(() => results ? extractRouteState(results.old_algo.segments, currentTime) : null, [results, currentTime]);

  return (
    <div className="app-container">
      {/* Sidebar Dashboard */}
      <div className="dashboard">
        <div className="dashboard-header">
          <div className="logo-area">
            <Zap size={24} color="#38bdf8" />
            <h1>FleetMaster <span>Pro</span></h1>
          </div>
          <p>Traffic-Aware Route Comparison (Simulated Playback)</p>
        </div>
        
        <div className="controls-card glass-panel">
          <h3>Routing Input</h3>
          <div className="points-status">
            <div className="status-indicator">
              <span className="dot active"></span>
              {points.length} / 10 Points Placed (1 depot + up to 9 stops)
            </div>
            {points.length === 0 && <span className="hint">Click inside the dashed box on the map to add the start depot</span>}
            {points.length === 1 && <span className="hint">Now click to add delivery stops</span>}
          </div>
          {notice && <p className="hint" style={{color: '#fbbf24', margin: '8px 0 0'}}>{notice}</p>}
          
          <div className="button-group">
            <button 
              className="btn btn-primary" 
              onClick={handleCalculate}
              disabled={points.length < 2 || loading}
            >
              {loading ? (
                <><span className="spinner"></span> Dispatching...</>
              ) : (
                <>Deploy Fleet <ChevronRight size={18} /></>
              )}
            </button>
            <button className="btn btn-clear" onClick={handleClear}>Reset</button>
          </div>
          {loading && (
            <p className="hint" style={{margin: '8px 0 0'}}>
              The server sleeps when idle; the first request can take up to a minute.
            </p>
          )}
        </div>

        <ResearchPanel />
        
        {results && !loading && (
          <div className="results-container">
            <div className="view-toggles" style={{display: 'flex', gap: '5px', marginBottom: '15px'}}>
                <button className={`btn ${viewMode === 'both' ? 'btn-primary' : 'btn-clear'}`} style={{flex: 1, padding: '8px'}} onClick={() => setViewMode('both')}>Both</button>
                <button className={`btn ${viewMode === 'new' ? 'btn-primary' : 'btn-clear'}`} style={{flex: 1, padding: '8px'}} onClick={() => setViewMode('new')}>TD+ACO</button>
                <button className={`btn ${viewMode === 'old' ? 'btn-primary' : 'btn-clear'}`} style={{flex: 1, padding: '8px'}} onClick={() => setViewMode('old')}>Static</button>
            </div>
          
            <div className="metrics-grid glass-panel active-panel">
              <MetricBlock 
                icon={Navigation} 
                label="Total Distance" 
                oldVal={results.old_algo.metrics.distance_km} 
                newVal={results.new_algo.metrics.distance_km} 
                unit="km" 
              />
              <MetricBlock 
                icon={Clock} 
                label="Est. Time" 
                oldVal={results.old_algo.metrics.duration_sec / 60} 
                newVal={results.new_algo.metrics.duration_sec / 60} 
                unit="min" 
              />
              <MetricBlock 
                icon={Droplets} 
                label="Est. Fuel" 
                oldVal={results.old_algo.metrics.fuel_l} 
                newVal={results.new_algo.metrics.fuel_l} 
                unit="L" 
              />
              <MetricBlock 
                icon={Wind} 
                label="Est. CO₂" 
                oldVal={results.old_algo.metrics.co2_g / 1000} 
                newVal={results.new_algo.metrics.co2_g / 1000} 
                unit="kg" 
              />
            </div>
            
            <p style={{fontSize: '11px', lineHeight: 1.5, color: '#94a3b8', margin: '10px 2px 0'}}>
              Both routes are timed in the same forecast traffic
              {results.departure_time_sec != null ? `, departing ${String(Math.floor(results.departure_time_sec / 3600)).padStart(2, '0')}:00` : ''}.
              {' '}Percentages compare TD + ACO with Static + Greedy. Fuel and CO₂ are estimates from a simplified speed-band model.
            </p>

            <div className="playback-controls glass-panel" style={{marginTop: '15px', padding: '15px'}}>
               <h3 style={{marginTop: 0}}>Playback Center</h3>
               <div className="progress-bar" style={{height: '6px', background: '#334155', borderRadius: '3px', overflow: 'hidden', margin: '15px 0'}}>
                  <div className="progress-fill" style={{width: `${totalDuration > 0 ? Math.min(100, (currentTime / totalDuration) * 100) : 100}%`, height: '100%', background: '#38bdf8', transition: 'width 0.1s linear'}}></div>
               </div>
               <div className="control-buttons" style={{display: 'flex', justifyContent: 'center', gap: '15px'}}>
                  <button className="btn btn-clear" style={{padding: '8px'}} onClick={handleReset}><RotateCcw size={20}/></button>
                  <button className="btn btn-primary" style={{padding: '8px 16px', borderRadius: '20px'}} onClick={handlePlayPause}>
                     {isPlaying ? <Pause size={20}/> : <Play size={20}/>}
                  </button>
                  <button className="btn btn-clear" style={{padding: '8px'}} onClick={() => setPlaybackSpeed(s => s === 2 ? 0.5 : s === 0.5 ? 1 : 2)}>
                     <FastForward size={20}/> {playbackSpeed}x
                  </button>
               </div>
            </div>
          </div>
        )}
      </div>
      
      {/* Map */}
      <div className="map-container" style={{position: 'relative'}}>
        
        {/* Live Telemetry Overlay */}
        {results && (
           <div className="telemetry-overlay" style={{position: 'absolute', top: 20, right: 20, zIndex: 1000, display: 'flex', flexDirection: 'column', gap: '10px'}}>
              {(viewMode === 'both' || viewMode === 'new') && currentNewState && (
                  <TelemetryCard title="TD + ACO (Green)" borderColor="#10b981" titleColor="#34d399"
                      state={currentNewState} segments={results.new_algo.segments} currentTime={currentTime} />
              )}
              {(viewMode === 'both' || viewMode === 'old') && currentOldState && (
                  <TelemetryCard title="Static + Greedy (Red)" borderColor="#e11d48" titleColor="#fb7185"
                      state={currentOldState} segments={results.old_algo.segments} currentTime={currentTime} />
              )}
           </div>
        )}

        <MapContainer 
          center={[39.9, 116.4]} 
          zoom={11} 
          style={{ height: '100%', width: '100%', background: '#0b1120' }}
          wheelPxPerZoomLevel={120}
        >
          <TileLayer
            url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
            maxZoom={19}
          />
          <MapClickHandler onMapClick={handleMapClick} />
          {!results && (
            <Rectangle bounds={AREA_BOUNDS} interactive={false}
              pathOptions={{ color: '#38bdf8', weight: 2, dashArray: '6 8', fill: false }} />
          )}
          {bounds && <FitBounds bounds={bounds} />}
          
          {/* User Input Points */}
          {!results && points.map((pt, i) => (
            <Marker 
              key={`pt-${i}`} 
              position={[pt.lat, pt.lon]} 
              icon={i === 0 ? createLabelIcon("START", "#3b82f6", false) : createNumberedIcon(i, "#64748b", false)} 
            />
          ))}

          {/* AI Result Routes */}
          {results && (
            <React.Fragment>
              
              {/* Old Route */}
              <AnimatedRoute 
                 segments={results.old_algo.segments}
                 color="#e11d48"
                 activeColor="#f43f5e"
                 dimColor="#881337"
                 currentTime={currentTime}
                 isActive={viewMode === 'both' || viewMode === 'old'}
              />
              
              {/* New Route */}
              <AnimatedRoute 
                 segments={results.new_algo.segments}
                 color="#10b981"
                 activeColor="#34d399"
                 dimColor="#064e3b"
                 currentTime={currentTime}
                 isActive={viewMode === 'both' || viewMode === 'new'}
              />
              
              {points.map((pt, i) => {
                 if (i === 0) {
                     return <Marker key={`res-pt-${i}`} position={[pt.lat, pt.lon]} icon={createLabelIcon("START / END", "#3b82f6", false)} />
                 }
                 
                 // Determine visit order for this point based on active view mode
                 let activeAlgo = viewMode === 'old' ? results.old_algo : results.new_algo;
                 // ordered_indices maps: visit step -> delivery index
                 // Example: [0, 2, 1, 0] means Visit 1 is delivery 2 (points[2])
                 let visitOrder = activeAlgo.ordered_indices.indexOf(i);
                 if (visitOrder === -1) visitOrder = i; // Fallback
                 
                 return (
                 <Marker 
                   key={`res-pt-${i}`} 
                   position={[pt.lat, pt.lon]} 
                   icon={createNumberedIcon(visitOrder, viewMode === 'old' ? "#e11d48" : "#10b981", false)} 
                 />
                 )
              })}
            </React.Fragment>
          )}
        </MapContainer>
      </div>
    </div>
  );
}

export default App;
