import React from 'react';
import { BookOpen } from 'lucide-react';

// Headline results of the research study (revised manuscript, Dec 2026).
// Source: BTP-Project, revision/results/tables.txt and the manuscript abstract.
// Mean realized cost per instance in GBP (fixed vehicle + driver + fuel cost),
// 30 test instances per size, 3 colony seeds each, equal budget of 2,000 plans.
const COSTS = [
  { method: 'Classical ACO', c20: 236.5, c50: 485.4, c100: 925.5 },
  { method: 'TD-ACO', c20: 236.0, c50: 484.4, c100: 919.8 },
  { method: 'TD-ACO-CA', c20: 233.8, c50: 451.9, c100: 838.4 },
  { method: 'LG-ACO', c20: 237.8, c50: 435.3, c100: 775.0 },
];
const BEST = { c20: 'TD-ACO-CA', c50: 'LG-ACO', c100: 'LG-ACO' };

const cell = { padding: '6px 8px', textAlign: 'right', borderBottom: '1px solid rgba(255,255,255,0.06)' };
const head = { ...cell, color: '#94a3b8', fontWeight: 600 };

export default function ResearchPanel() {
  return (
    <details className="glass-panel research-panel">
      <summary>
        <BookOpen size={18} color="#38bdf8" />
        <span>Research study: results</span>
      </summary>

      <div className="research-body">
        <p>
          The study plans a whole fleet (several depots, two vehicle classes, 20–100 customers) with
          {' '}<strong>LG-ACO</strong>, an ant colony whose guidance is corrected by a learned term.
          Plans are made with congestion forecasts and costed under the speeds that were actually
          observed, on 90 test instances from held-out T-Drive days.
        </p>

        <table style={{ width: '100%', borderCollapse: 'collapse', fontSize: '12px', margin: '12px 0 4px' }}>
          <caption style={{ captionSide: 'top', textAlign: 'left', color: '#94a3b8', fontSize: '11px', paddingBottom: '6px' }}>
            Mean realized cost per instance (£), equal budget of 2,000 plans
          </caption>
          <thead>
            <tr>
              <th style={{ ...head, textAlign: 'left' }}>Method</th>
              <th style={head}>20</th>
              <th style={head}>50</th>
              <th style={head}>100</th>
            </tr>
          </thead>
          <tbody>
            {COSTS.map((r) => (
              <tr key={r.method}>
                <td style={{ ...cell, textAlign: 'left' }}>{r.method}</td>
                {['c20', 'c50', 'c100'].map((k) => (
                  <td key={k} style={{ ...cell, fontWeight: BEST[k] === r.method ? 700 : 400 }}>
                    {r[k].toFixed(1)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="research-note">Columns: number of customers. Lowest cost in bold.</p>

        <ul>
          <li>
            Against time-dependent ACO, LG-ACO lowers the realized cost by <strong>10.1%</strong> (50 customers)
            and <strong>15.7%</strong> (100 customers); against the class-aware colony TD-ACO-CA by 3.6% and 7.5%.
            For 20 customers there is no gain.
          </li>
          <li>
            With a common time-dependent local search applied to every method, these advantages shrink to
            about 5% and 5%, and to 1.5% and 3%.
          </li>
          <li>
            The external solver PyVRP, at matched computing time and with the same local search, is
            1.5–2.2% cheaper than LG-ACO at every size. The improvement holds within the ant-colony
            framework; it is <strong>not</strong> state of the art.
          </li>
          <li>
            The gain comes from fleet-mix and route-opening decisions. On these data the congestion
            forecast and the road-network embedding do not reduce cost.
          </li>
          <li>
            The congestion forecaster (TCFMu, XGBoost) reaches 65.4% accuracy on held-out days,
            against 59.9% for a historical profile.
          </li>
        </ul>

        <p className="research-note">
          Fuel, CO₂ and cost are model estimates, not measurements. This demo does not run LG-ACO:
          the percentages it shows are for the stops you click and are not results of the study.
          Code and results:{' '}
          <a href="https://github.com/psp2535/BTP-Project" target="_blank" rel="noreferrer">BTP-Project</a>.
        </p>
      </div>
    </details>
  );
}
