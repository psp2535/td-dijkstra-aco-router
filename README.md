# 🚚 FleetMaster Pro — Traffic-Aware Green Route Planner (Demo)

An interactive web demo that plans one delivery tour on the real road network of central Beijing and compares a **classical router** with a **traffic-aware, ACO-optimised router**, showing the difference in distance, travel time, estimated fuel and estimated CO₂.

🌐 **Live Demo:** [fleetmaster-api.vercel.app](https://fleetmaster-api.vercel.app/)

![FleetMaster Pro comparing the classical route (red) with the traffic-aware ACO route (green)](docs/screenshot.png)

This is the demo application of our B.Tech project at **ABV-IIITM Gwalior** on traffic-aware green vehicle routing. It is an illustration, not the experiment of the research study — see [Demo and research study](#-demo-and-research-study) for the difference.

---

## ✨ Key Features

- **Traffic-Aware Routing:** Uses a forecast of road congestion to calculate travel times.
- **ACO-Based Optimisation:** Applies a Max-Min Ant System (MMAS) to choose the order of the delivery stops.
- **Real-World Road Network:** Uses OpenStreetMap data of central Beijing.
- **Like-for-Like Comparison:** Both routes are timed in the same forecast traffic, so the difference comes from the routes and not from the way they are measured.
- **Green Route Planning:** Estimates distance, travel time, fuel consumption and CO₂ emissions.
- **Interactive Visualisation:** Displays routes, road names, vehicle speeds and animated playback.
- **Desktop and Phone:** On narrow screens the panel sits above the map and the trip cards run along the bottom of the map.

---

## 👥 Team

| Name | GitHub | LinkedIn |
|---|---|---|
| **Pathange Sai Pranav** | [@psp2535](https://github.com/psp2535) | [LinkedIn](https://www.linkedin.com/in/pathangesaipranav/) |
| **Chakali Surendra** | [@suri5790](https://github.com/suri5790) | [LinkedIn](https://www.linkedin.com/in/surendrachakali/) |
| **Duppala Satwik** | [@Satwik2529](https://github.com/Satwik2529) | [LinkedIn](https://www.linkedin.com/in/satwik2529dsk/) |
| **Gedela Sasidhar Chakrapani** | [@Sasidhar1906](https://github.com/Sasidhar1906) | [LinkedIn](https://www.linkedin.com/in/sasidhar1906/) |

**Supervisor:** Dr. Bhanu Chander, ABV-IIITM Gwalior

---

## 🗺️ How to Use

1. Open the [live demo](https://fleetmaster-api.vercel.app/).
2. **Click inside the dashed box** on the map to place the depot (first click), then up to 9 delivery stops. The box is the routing area in central Beijing; a click outside it is ignored and a hint explains why.
3. Press **Deploy Fleet**.
4. Compare the two routes using **Both**, **TD+ACO** and **Static**. Use the **Playback Center** to play, pause, restart or change the speed (0.5×, 1×, 2×). While a vehicle drives, its card shows the current road, its speed and the elapsed time; once the vehicle is back at the depot, the card shows the trip's average speed and total time.
5. Press **Reset** to plan a new route. While results are shown, clicks on the map do not add points.

> The backend runs on Render's free tier and sleeps when idle, so the first request can take 30–60 seconds while it wakes up; the page shows a hint while it waits.

<p align="center"><img src="docs/screenshot_mobile.png" alt="The demo on a phone: the panel above the map, the trip cards along the bottom" width="260"></p>

---

## ⚙️ How It Works

Both algorithms run on the OpenStreetMap drive network of central Beijing (~15 × 15 km, 10,149 intersections and 22,554 road segments). One vehicle leaves the depot at **19:00**, visits every stop and returns to the depot.

| | Static + Greedy (Red) | TD + ACO (Green) |
|---|---|---|
| **Path between stops** | Static Dijkstra: fixed road speeds (the OSM speed limit, or 30 km/h where none is tagged) | Time-Dependent Dijkstra: road speeds that follow the congestion forecast |
| **Stop order** | Greedy Nearest Neighbour | Max-Min Ant System — 20 ants × 50 iterations |
| **Traffic awareness when planning** | None | Hourly congestion forecast (see below) |

**How the two routes are compared.** The red route is *planned* without traffic, but it is then *driven* in the same forecast traffic as the green route. All reported numbers (time, fuel, CO₂, speeds in the playback) are computed under that one traffic model for both routes.

**Traffic model.** The Beijing area is divided into a 30 × 30 grid (cells of roughly 3 km × 2.3 km; 36 of them cover the routing area). Each road segment takes the free-flow speed of its cell, measured from the Microsoft T-Drive taxi GPS data, multiplied by a factor for the cell's forecast congestion level in that hour (free flow ≈ 1.0, moderate ≈ 0.5, congested ≈ 0.2), interpolated between hours.

**Fuel and CO₂.** A simplified speed-band model for one heavy-duty vehicle (25 L/100 km base rate, 2.6 kg CO₂ per litre, no payload): consumption per km is lowest at 30–60 km/h, 40 % higher at 10–30 km/h and twice as high below 10 km/h. These are rough estimates for comparing two routes, not measurements.

```text
React + Leaflet UI (Vercel) ──POST /api/compare──▶ FastAPI backend (Render, Docker)
                                                    ├── OSMnx road graph
                                                    ├── Hourly congestion forecast table
                                                    ├── Static & Time-Dependent Dijkstra
                                                    └── Greedy vs MMAS-ACO stop ordering
```

---

## ⚠️ Limitations

Please read the numbers the demo shows with these points in mind.

- **The forecast is a fixed table, not a live model.** `data/processed/congestion_predictions.csv` was produced offline by an early version of our XGBoost congestion forecaster (TCFMu) from T-Drive data of February 2008. It covers **19:00–23:00 only** and agrees with the observed congestion level in 66 % of its 2,018 cell-hours. This is why the demo departs at 19:00: at any other hour there is no forecast and every cell would count as free flow. The backend does not run a model and does not know today's traffic.
- **Traffic is coarse.** All road segments inside one grid cell share the same speed, whatever the type of road.
- **One vehicle, one depot, no capacities or time windows.** The stop order is chosen to minimise travel time; fuel is reported but not optimised.
- **ACO is a heuristic.** The stop order is usually close to the best possible for up to 9 stops, but this is not guaranteed, and the green route is not guaranteed to be better on every metric for every set of stops.
- **The static baseline is deliberately simple.** It shows what is gained by planning with traffic and a better stop order; it is not a state-of-the-art competitor.
- **The savings shown are for the stops you clicked.** They are not results of the research study and should not be quoted as such.

---

## 🔬 Demo and Research Study

The research study behind the project (current manuscript title: *Learning-Guided Ant Colony Optimization for Time-Dependent Multi-Depot Green Vehicle Routing With Forecast Urban Traffic*) addresses a larger problem than this demo.

| | This demo | Research study |
|---|---|---|
| **Fleet** | One vehicle | Several vehicles of different classes |
| **Depots** | One | Several |
| **Objective** | Travel time of one tour | Total cost: fixed vehicle cost + driver cost + fuel cost |
| **Fuel model** | Simplified speed bands | Comprehensive modal emission model |
| **Optimiser** | Small MMAS for the stop order | Fleet-level ACO, with and without learned guidance |
| **Traffic** | Fixed forecast table for one evening | Forecaster evaluated on held-out days |
| **Evaluation** | None — an interactive illustration | Held-out test instances with paired statistical tests |

The research code, data and results are kept in a separate repository, [BTP-Project](https://github.com/psp2535/BTP-Project).

### Results of the research study

These results come from the revised manuscript (December 2026) and the result files in BTP-Project (`revision/results`, `revision/results_strongbl`). The demo shows them in the **Research study: results** panel. The demo itself does not run LG-ACO.

The study plans a fleet with several depots and two vehicle classes for 20, 50 and 100 customers. Plans are made with congestion forecasts and costed under the speeds that were actually observed, on 90 test instances from held-out T-Drive days (30 per size, 3 colony seeds each). Every method gets the same budget of 2,000 constructed plans.

**Mean realized cost per instance (£: fixed vehicle, driver and fuel cost)**

| Method | 20 customers | 50 customers | 100 customers |
|---|---:|---:|---:|
| Classical ACO | 236.5 | 485.4 | 925.5 |
| TD-ACO (time-dependent ACO) | 236.0 | 484.4 | 919.8 |
| TD-ACO-CA (class-aware TD-ACO) | **233.8** | 451.9 | 838.4 |
| LG-ACO (learning-guided ACO) | 237.8 | **435.3** | **775.0** |

- Against TD-ACO, LG-ACO lowers the realized cost by **10.1%** (50 customers) and **15.7%** (100 customers). Against TD-ACO-CA it lowers the cost by 3.6% and 7.5%. For 20 customers there is no gain.
- When the same time-dependent local search is applied to every method, these advantages shrink to about 5% and 5% against TD-ACO, and to 1.5% and 3% against TD-ACO-CA.
- The external solver PyVRP, at matched computing time and with the same local search, is 1.5–2.2% cheaper than LG-ACO with local search at every size. **The improvement holds within the ant-colony framework; it is not state of the art.**
- Ablations show that the gain over TD-ACO comes from decisions on fleet mix and on when to open routes. On these data, neither the congestion forecast nor the road-network graph embedding reduces cost.
- The congestion forecaster TCFMu (XGBoost) reaches 65.4% state accuracy on held-out days. A historical profile reaches 59.9%.
- Fuel, CO₂ and cost are estimates from a published emission model. They are not measurements, and the model was not calibrated against a particular fleet.

Earlier versions of this project, including the first README of this repository, reported results for a GNN-enhanced "DeepACO" model ("23 % less CO₂", "75 % fewer iterations"). They could not be reproduced from the code and are withdrawn. DeepACO (Ye et al.) and IM-VRM (Saxena et al.) are prior work by other authors and are cited in the manuscript.

---

## 📊 Reported Metrics

| Metric | Description |
|---|---|
| Distance (km) | Total distance travelled |
| Travel Time | Journey duration in the forecast traffic |
| Fuel (L) | Estimated fuel consumption |
| CO₂ | Estimated carbon emissions |
| Average Congestion | Mean forecast congestion level (0–2) of the road segments used |
| Runtime (sec) | Algorithm execution time |

The percentage beside each metric is the change of the green route relative to the red route:

```text
Change (%) = (New value − Old value) / Old value × 100
```

A negative value (shown in green with a down arrow) means the green route is lower on that metric.

---

## 🔌 API

### `POST /api/compare`

**Example Request:**

```json
{
  "depot": {
    "lat": 39.9042,
    "lon": 116.4074
  },
  "deliveries": [
    {
      "lat": 39.9289,
      "lon": 116.3883
    },
    {
      "lat": 39.8856,
      "lon": 116.4317
    }
  ]
}
```

All points must lie within **lat 39.83–39.97, lon 116.32–116.48**, otherwise the API returns `400`. Each point is moved to the nearest road intersection.

The response contains `departure_time_sec` (seconds after midnight) and `old_algo` and `new_algo`, each containing:

- `metrics`: `distance_km`, `duration_sec`, `fuel_l`, `co2_g`, `avg_congestion`, `runtime_sec`.
- `ordered_indices`: The visiting order of the points.
- `segments`: Per-road-segment `name`, `length_m`, `duration_sec`, `speed_kmh` and `coords` for drawing and playback.

The same request always returns the same routes: the ant colony uses a fixed random seed.

Interactive API documentation is served at `/docs` on the backend.

---

## 💻 Run Locally

**Backend** (Python 3.10+):

```bash
git clone https://github.com/psp2535/td-dijkstra-aco-router.git
cd td-dijkstra-aco-router
pip install -r requirements.txt
uvicorn api_server:app --port 8000
```

The Beijing road graph and congestion data are included in `data/processed/`, so no download is needed.

**Frontend** (Node.js 20.19+ or 22.12+), in a second terminal:

```bash
cd ui
npm install
npm run dev
```

Open the URL Vite prints (usually http://localhost:5173). The dev server forwards `/api` requests to the backend on port 8000.

---

## 🚀 Deployment

| Part | Platform | Setup |
|---|---|---|
| Frontend | **Vercel** | Root directory `ui`, build `npm run build`, output `dist`. Set `VITE_API_URL` to the backend URL. |
| Backend | **Render** | Built from the `Dockerfile`; listens on Render's `PORT`. |

Vercel redeploys the frontend on every push to `main`; Render does the same for the backend when auto-deploy is enabled.

---

## 📁 Repository Structure

```text
td-dijkstra-aco-router/
├── api_server.py                  # FastAPI backend: /api/compare, greedy and MMAS stop ordering
├── Dockerfile                     # Backend container (Render)
├── requirements.txt               # Backend dependencies
├── src/
│   ├── models/osmnx_routing.py    # Static & time-dependent Dijkstra on the OSM graph
│   ├── models/dijkstra_routing.py # Loaders for the congestion table and speed ratios
│   ├── features/metrics.py        # Fuel and CO₂ estimate
│   └── utils/helpers.py           # Haversine distance, config loader
├── data/processed/
│   ├── beijing_road_graph.graphml # OSM drive network of central Beijing
│   ├── congestion_predictions.csv # Forecast congestion level per grid cell and hour
│   ├── grid_congestion_stats.csv  # Observed speed ratios per congestion level
│   ├── cell_free_flow_speeds.csv  # Free-flow speed per grid cell
│   └── synthetic_fleet.json       # Vehicle parameters (the first vehicle is used)
├── config/default_config.yaml     # Grid and vehicle parameters
├── ui/                            # React 19 + Vite + React-Leaflet frontend
│   └── src/
│       ├── App.jsx                # Map, controls, metrics and playback
│       ├── routeState.js          # Vehicle position, road and speed at a playback time
│       ├── ResearchPanel.jsx      # "Research study: results" panel
│       └── index.css              # Styles, including the phone layout
└── docs/                          # Screenshots (desktop and phone)
```

The repository holds only what the web app needs. The files of the earlier offline pipeline (`main.py`, the notebooks, the other routing and learning modules and their output files) were removed; they remain in the git history up to commit `43d858e`.

---

## 📝 Recent Changes to the Web App

- **31 Dec 2026** (`2417782`): On phones, the two trip cards sit side by side along the bottom of the map, and the map fits the route above them, so they no longer cover the route.
- **31 Dec 2026** (`b6eff66`): The selected view button (**Both**, **TD+ACO**, **Static**) is readable. The **START / END** label sits above the depot with a pointer, so the vehicle marker no longer covers it.
- **31 Dec 2026** (`4f1b1fc`): The map now appears on phones; before, the fixed-width panel left it 0 px wide. Metric values stay on one line.
- **15 Dec 2026** (`f965390`): At the end of playback the trip cards show "Back at depot" with the average speed and trip time, instead of a speed of 0 km/h. The routing area is drawn as a dashed box and clicks outside it are rejected, and the page shows a hint while the backend wakes up.

---

## 🛠️ Tech Stack

**Frontend:** React 19, Vite, Leaflet / React-Leaflet, Axios, Lucide icons.

**Backend:** FastAPI, Uvicorn, OSMnx, NetworkX, NumPy, Pandas.

**Algorithms:** Dijkstra, Time-Dependent Dijkstra, MMAS-ACO, Greedy Nearest Neighbour.

**Data:** Microsoft T-Drive taxi trajectories (traffic), © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors (road network and map tiles).

**Hosting:** Vercel (Frontend), Render (Backend).

---
