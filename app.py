# app.py
# LEO Flood Routing Demo — Bilingual (English / Traditional Chinese)

import io
import math
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from leo_flood_demo_v3i import (
    WalkerConstellation,
    STARLINK_LIKE,
    KUIPER_LIKE,
    RoutingConfig,
    estimate_link_usage,
    dijkstra_static,
    dijkstra_load_aware,
    dijkstra_multi,
    monte_carlo,
    build_sparse_active_set,
    find_reachable_dst,
)

# ============================================================
# Page config — must be the first Streamlit call
# ============================================================
st.set_page_config(
    page_title="LEO Network Routing Simulator | LEO 星際網絡路由模擬器",
    layout="wide",
)

# ============================================================
# Bilingual string table
# ============================================================
LANG: dict = {
    "EN": {
        # ── Main panel ──────────────────────────────────────────
        "main_title": "🛰️ LEO Constellation Network Routing Simulator",
        "welcome_md": """
### Welcome to the Space Courier Dispatch Center!
In a Low Earth Orbit satellite network, **data travels like a package** — it must find the
**fastest, least-congested path** through hundreds of satellites.

**Your mission:**
- Forward data from a ground uplink point **(Source)** to a remote server **(Destination)**
- Tune routing algorithm preferences: shortest path, or detour around congestion hotspots?

Try different settings to discover which strategy saves your data when space traffic jams strike.
""",

        # ── Sidebar ─────────────────────────────────────────────
        "lang_label": "🌐 Language / 語言",
        "sidebar_header": "🛠️ Routing Strategy Control",
        "mode_label": "Constellation Preset",
        "mode_help": (
            "Starlink: dense LEO constellation, good for observing multi-path routing\n"
            "Kuiper: emphasises convergence toward gateways\n"
            "Sparse: simulates a TinyLEO-style sparse constellation"
        ),
        "params_expander": "📖 Parameter Guide",
        "params_role": "**You are the navigation AI for a 'Space Courier':**",
        "params_delay": "- **Delay weight**: Prefers the geometrically shortest path (straight sprint).",
        "params_queue": "- **Congestion weight**: Avoids congested links — detours around hotspots.",
        "params_usage": "- **Usage weight**: Prefers balanced load — avoids overusing backbone links.",
        "traffic_subheader": "🌆 Traffic / Hotspot",
        "congestion_btn": "🔥 Max Congestion Mode",
        "congestion_warn": "Max Congestion activated: high hotspot density + near-saturated utilization.",
        "hotspot_density_label": "Hotspot density",
        "hotspot_density_help": "Fraction of links that become high-load hotspots (0 = uniform, 0.5 = many congested).",
        "hotspot_rho_label": "Hotspot utilization ρ",
        "hotspot_rho_help": "Average utilization of hotspot links (closer to 1 → worse queueing delay).",
        "weights_subheader": "🧠 Routing Weight Settings",
        "w_delay_label": "🚀 Speed Priority (w_delay)",
        "w_delay_help": "Higher = prefer geometrically shorter paths (straight-line courier).",
        "w_queue_label": "🚦 Congestion Avoidance (w_queue)",
        "w_queue_help": "Higher = more aggressively avoid high-queue / high-utilization links.",
        "w_usage_label": "🩺 Load Balancing (w_usage)",
        "w_usage_help": "Higher = spread traffic evenly, avoid overloading backbone links.",
        "w_contact_label": "📡 Geometry Quality (w_contact)",
        "w_contact_help": "Weight for ISL distance / contact quality; fine-tunes sensitivity to link length.",
        "w_gateway_label": "🏠 Gateway Preference (w_gateway, Kuiper only)",
        "w_gateway_help": "Higher = prefer routes closer to ground gateways.",
        "mc_subheader": "🎲 Monte Carlo Settings",
        "trials_label": "Trials (samples)",
        "trials_help": "Number of random trials; more = smoother CDF but slower computation.",
        "cases_subheader": "🎓 Tutorial Cases",
        "case_label": "Select Tutorial Case",
        "case_options": ["None", "Case 1: Urban Congestion", "Case 2: Sparse TinyLEO Challenge"],
        "case_help": (
            "Case 1: Dense constellation + high hotspot — observe Static vs Multi difference\n"
            "Case 2: Dense vs Sparse — observe latency and capacity changes"
        ),
        "case1_hint": (
            "- Suggested mode: **Starlink (dense)**\n"
            "- Tip: Raise Hotspot density and see if Multi stays more stable than Static."
        ),
        "case2_hint": (
            "- Suggested mode: **Sparse (TinyLEO-like)**\n"
            "- Tip: Compare Dense/Sparse CDF and throughput to feel 'fewer satellites, same demand'."
        ),
        "endpoints_subheader": "📍 Path Endpoints",
        "src_plane_label": "Source plane index m",
        "src_plane_help": "Orbital plane index of the source satellite (0 ~ M-1).",
        "src_sat_label": "Source sat index n",
        "src_sat_help": "Satellite index within the source plane (0 ~ N-1).",
        "dst_plane_label": "Destination plane index m",
        "dst_plane_help": "Orbital plane index of the destination satellite.",
        "dst_sat_label": "Destination sat index n",
        "dst_sat_help": "Satellite index within the destination plane.",
        "run_btn": "▶ Run Simulation",
        "run_btn_help": "Run one Monte Carlo latency simulation for the selected src/dst pair.",

        # ── Step 1 ───────────────────────────────────────────────
        "step1_heading": "### Step 1: Baseline Paths (like three different navigation apps)",
        "error_unreachable": (
            "Source/destination is unreachable under the current topology and failure settings. "
            "Please adjust parameters or endpoint indices."
        ),
        "metric_static_hops": "Static hops",
        "metric_la_hops": "Load-aware hops",
        "metric_mc_hops": "Multi hops",
        "topo_title": "Satellite Network Path Visualization (Plane vs Satellite index)",
        "src_legend": "Source (You)",
        "dst_legend": "Destination (Server)",
        "topo_caption": (
            "This chart is a flat constellation map. "
            "The three lines represent three different routing suggestions."
        ),
        "viz_heading": "### 🌌 Constellation Visualization & Info",

        # ── Tabs ─────────────────────────────────────────────────
        "tab_geo": "🌐 Global Satellite Routing Map",
        "tab_info": "🛰️ Constellation Info",
        "tab_tutorial": "📖 Tutorial & Guide",

        # ── Tab geo ──────────────────────────────────────────────
        "geo_info": "💡 Drag to rotate the globe and observe how each routing strategy crosses densely populated cities.",
        "show_static_label": "Show Static path",
        "show_la_label": "Show Load-aware path",
        "show_mc_label": "Show Multi-constraint path",
        "show_topology_label": "🛰️ Show Satellite Topology (blue=active, grey=removed)",
        "show_orbits_label": "🔵 Show Orbital Planes",
        "geo_caption": (
            "Red dots = globally dense cities (default Hotspots). "
            "Try increasing w_queue / w_usage to see if paths avoid these regions."
        ),
        "globe_title": "🛰️ Global Satellite Routing Path Visualization",
        "orbit_legend": "Orbital Planes",
        "sat_active_legend": "Satellite (active)",
        "sat_removed_legend": "Satellite (removed)",
        "sat_all_legend": "Constellation",
        "hotspot_legend": "Traffic Hotspots",
        "path_prefix": "Path",
        "src_marker": "Source Satellite",
        "dst_marker": "Destination Satellite",

        # ── Tab info ─────────────────────────────────────────────
        "info_heading": "#### 🛰️ Constellation Overview",
        "info_mode": "**Mode**",
        "info_sats": "**Satellites**",
        "info_alt": "**Altitude**",
        "info_incl": "**Inclination**",
        "info_src": "**Source**",
        "info_dst": "**Destination**",
        "info_gw": "**Gateways**",
        "info_sparse": "**Sparse active sats**",
        "info_sparse_removed": "removed",
        "info_desc": (
            "\nThis tab is your mission overview:\n"
            "- The Globe tab shows routing paths, satellite topology, and orbital planes\n"
            "- This tab records constellation settings and endpoints for the current experiment\n"
            "- The Tutorial tab explains algorithms and provides usage guidance"
        ),

        # ── Step 2 ───────────────────────────────────────────────
        "step2_heading": "### Step 2: Latency CDF Under Random Traffic (Who's stuck in congestion?)",
        "step2_error": "Baseline path is unreachable; cannot run Monte Carlo simulation.",
        "step2_status": "🚚 Simulating random traffic conditions (Monte Carlo)...",
        "step2_write1": "1️⃣ Generating random traffic hotspot and utilization distributions.",
        "step2_write2": "2️⃣ Computing actual latency for Static / Load-aware / Multi / Flood in each scenario.",
        "step2_done": "✅ Simulation complete. Analyzing results...",
        "metric_static_avg": "Avg Latency (Static)",
        "metric_mc_avg": "Avg Latency (Multi)",
        "metric_flood_success": "Flood Success Rate",
        "metric_flood_valid": "Flood Valid Sample Ratio",
        "cdf_title": "Latency CDF (Static / Load-aware / Multi-constraint / Flood)",
        "cdf_x_label": "End-to-end latency (ms)",
        "flood_inf_caption": (
            "⚠️ Flood routing failed in {n}/{total} trials (∞ values), excluded from CDF. "
            "Flood CDF reflects successful routes only."
        ),
        "download_cdf": "📥 Download Latency CDF CSV",
        "cost_expander": "⚖️ Cost-space CDF (Multi vs Flood score)",
        "cost_title": "Cost-space CDF: MC vs Flood score",
        "cost_x_label": "Multi-constraint cost (score)",
        "download_score": "📥 Download Cost-space CDF CSV",
        "no_flood_score": "No Flood cost-space data available for this simulation.",
        "interpretation_md": """
**How to read these charts?**

- If the Static CDF tail extends far right while Multi/Flood stay left → smart rerouting saves time.
- If the Flood success rate drops significantly → with this cos_threshold / hotspot setting,
  Flood is too constrained and tends to fail to find a path.
""",
        "idle_info": "Set parameters in the sidebar, then click '▶ Run Simulation' to start.",

        # ── Tutorial tab ─────────────────────────────────────────
        "tut_heading": "## 📖 Tutorial Guide — LEO Constellation Network Routing Simulator",
        "tut_leo_expander": "🌍 What is a LEO Satellite Constellation?",
        "tut_leo_md": """
**Low Earth Orbit (LEO) satellite constellations** consist of hundreds to thousands of satellites
at altitudes typically between 500–1200 km. Satellites communicate directly via
**ISL (Inter-Satellite Links)**, forwarding data hop-by-hop without landing at a ground station each time.

| Parameter | Starlink-like | Kuiper-like | Sparse (TinyLEO-like) |
|---|---|---|---|
| Orbital planes M | 24 | 6 | 24 (sparse) |
| Satellites / plane N | 22 | 11 | 22 (even-index active only) |
| Altitude | 550 km | 630 km | 550 km |
| Inclination | 53° | 51.9° | 53° |
| Cross-seam ISL | ✅ | ❌ | ✅ |

This simulator uses a **Walker-like** constellation where orbital planes are evenly spaced
and satellites are uniformly distributed within each plane.
""",
        "tut_algo_expander": "🧭 The Four Routing Algorithms",
        "tut_algo_md": """
### 1. Static Dijkstra
- **Edge weight**: Propagation delay (distance ÷ speed of light) + fixed processing delay (1.5 ms/hop)
- **Pros**: Fast, stable paths.
- **Cons**: Ignores real-time link load entirely; follows congested links during peak traffic.

### 2. Load-aware Dijkstra
- **Edge weight**: Static delay + `λ × usage_count` (λ = lambda_weight)
- `usage_count` is estimated from historical static-path link traversal counts.
- **Pros**: Avoids historically heavy links.
- **Cons**: Reflects history only; cannot respond to sudden traffic bursts.

### 3. Multi-constraint Dijkstra
- **Edge cost** is a weighted sum of normalised metrics:
```
cost = w_delay   × (base_delay   / delay_norm)
     + w_queue   × (queue_delay  / queue_norm)    ← queueing proxy
     + w_usage   × (usage_count  / usage_norm)    ← historical load
     + w_contact × (ISL distance / contact_norm)  ← geometry
     + w_gateway × (dist to GW   / contact_norm)  ← Kuiper only
```
- **Pros**: Flexibly balances delay, load, and geometry by tuning the sidebar weights.
- **Cons**: Still snapshot-based; requires manual weight tuning.

### 4. Directed Flood
- **Principle**: Expands from Source toward Destination using multi-constraint cost as edge weight,
  with geometric direction-cosine pruning.
  A candidate node is skipped if it is **farther from the destination** AND its
  **direction cosine < cos_threshold (default −0.5)**.
- **Pros**: Uses the actual per-trial `util_map` — finds the current-optimal path each trial.
- **Cons**: May fail to find a path (∞) under strict thresholds or sparse topologies.
""",
        "tut_globe_expander": "🌐 Interactive Globe Controls",
        "tut_globe_md": """
### Visualization Checkboxes
| Checkbox | Description |
|---|---|
| Show Static path | Blue dashed line — geometrically shortest |
| Show Load-aware path | Green solid line — avoids historically heavy links |
| Show Multi-constraint path | Orange solid line — multi-criteria weighted optimum |
| 🛰️ Show Satellite Topology | Blue dots = active; grey dots = removed (Sparse mode) |
| 🔵 Show Orbital Planes | Ground tracks of each orbital plane projected on the globe |

### Globe Interaction
- **Mouse drag**: Rotate the globe to view paths from different angles
- **Scroll**: Zoom in / out
- **Click a legend item**: Show / hide that layer
- **Double-click a legend item**: Isolate that layer (hide all others)

### Map Markers
- ⭐ Gold star: Source satellite
- 💎 Cyan diamond: Destination satellite
- 🔴 Red dots: Densely populated cities (default Hotspot regions)
""",
        "tut_cdf_expander": "📊 How to Read the CDF & Monte Carlo Simulation",
        "tut_cdf_md": """
**Monte Carlo simulation process:**
1. Randomly sample link utilization ρ for each ISL (controlled by hotspot_ratio / hotspot_rho)
2. Compute the actual end-to-end path cost for each routing strategy under this ρ sample
3. Repeat for `trials` iterations to build up the latency distribution

**Reading the CDF chart:**
- X-axis: End-to-end latency (ms) or multi-constraint cost (dimensionless)
- Y-axis: Cumulative fraction (0 → 1)
- A CDF curve further **left** = lower latency = better
- A longer **right tail** = more frequent high-latency events

**Flood CDF note:**
- Only successful routing trials appear in the Flood CDF line; failed trials (∞) are noted below the chart
- Flood success rate is shown in the top metric panel

**Cost-space CDF:**
- Compares Multi-constraint's predicted cost (a single value, repeated) against
  Flood's per-trial actual multi-constraint cost distribution
""",
        "tut_quickstart_expander": "🎮 Quick Start Guide",
        "tut_quickstart_md": """
1. **Select constellation mode** (sidebar "Constellation Preset")
   - Starlink → Dense; observe multi-path routing behaviour
   - Kuiper → Gateway preference; try raising `w_gateway`
   - Sparse → Limited satellites; observe detour routing

2. **Adjust traffic & hotspot settings**
   - `Hotspot density`: Fraction of congested links (0 = uniform, 0.5 = heavily congested)
   - `Hotspot utilization ρ`: Link utilization at hotspots (closer to 1 = worse queueing)
   - Click **🔥 Max Congestion Mode** to jump to an extreme scenario instantly

3. **Tune routing weights** (sidebar: w_delay / w_queue / w_usage / w_contact)

4. **Select source / destination satellites** (Plane index m + Sat index n)

5. **Click "▶ Run Simulation"** to execute Monte Carlo and view the CDF chart

6. **Switch to the Globe tab**, enable "Satellite Topology" or "Orbital Planes",
   then rotate the globe to trace the routing paths visually
""",
        "tut_glossary_expander": "📚 Glossary",
        "tut_glossary_md": """
| Term | Description |
|---|---|
| LEO | Low Earth Orbit — altitude < 2000 km |
| Walker Constellation | Evenly-distributed multi-plane satellite constellation design |
| RAAN | Right Ascension of Ascending Node — defines orbital plane orientation in space |
| ISL | Inter-Satellite Link — direct radio link between neighbouring satellites |
| ECI | Earth-Centered Inertial coordinate system (X/Y/Z in km) |
| Propagation Delay | Link distance ÷ speed of light (≈ 299,792 km/s) |
| Processing Delay | Fixed 1.5 ms per hop in this simulation |
| Queueing Delay | M/M/1 model: `ρ ÷ (1 − ρ) ÷ service_rate` |
| Utilization ρ | Link utilization (0 = idle, →1 = saturated; capped at 0.98 in simulation) |
| Hotspot | High-utilization link simulating traffic concentration above dense urban areas |
| Dijkstra | Shortest-path algorithm, time complexity O((V + E) log V) |
| CDF | Cumulative Distribution Function |
| Monte Carlo | Repeated random sampling to estimate a probability distribution |
| Directed Flood | Directional flood routing — expands toward destination, pruned by cosine threshold |
| Sparse / TinyLEO | Reduced-satellite sparse constellation referencing TinyLEO low-power architecture |
| cos_threshold | Directional filter for Directed Flood; −0.5 allows up to 120° lateral detour |
""",

        # ── Cost Analyzer tab ────────────────────────────────────
        "tab_calculator": "🧮 Cost Analyzer",
        "calc_title": "### 🧮 Interactive Multi-constraint Routing Cost Calculator",
        "calc_intro_md": """
In **Multi-constraint Dijkstra**, every ISL edge is scored by a weighted combination of five
normalised terms.  The algorithm picks the path with the **lowest total cost**.

$$
\\text{cost} = w_{{delay}} \\cdot \\frac{{d_{{base}}}}{{10}} +
               w_{{queue}} \\cdot \\frac{{\\rho/(1-\\rho)}}{{5}} +
               w_{{usage}} \\cdot \\frac{{\\text{usage}}}{{10}} +
               w_{{contact}} \\cdot \\frac{{\\text{ISL dist}}}{{10{,}000}}
$$

Adjust the sliders below to feel how **utilization ρ → 1** causes the queue term to
**explode exponentially**, forcing the algorithm to reroute around congested links.
""",
        "calc_weights_header": "🎯 Routing Weights (How much do you care?)",
        "calc_params_header": "📡 Link Conditions (Current link state)",
        "calc_w_delay": "Speed priority (w_delay)",
        "calc_w_queue": "Congestion avoidance (w_queue)",
        "calc_w_usage": "Load balancing (w_usage)",
        "calc_w_contact": "Geometry quality (w_contact)",
        "calc_base_delay": "Base propagation delay (ms)",
        "calc_util": "Link utilization ρ",
        "calc_usage_count": "Historical usage count (link traversals)",
        "calc_isl_dist": "ISL distance (km)",
        "calc_results_header": "#### 📊 Real-time Cost Breakdown",
        "calc_delay_score": "Delay term",
        "calc_queue_score": "Queue term",
        "calc_usage_score": "Usage term",
        "calc_contact_score": "Contact term",
        "calc_total_score": "Total route cost",
        "calc_total_help": "Lower = more likely to be chosen by Multi-constraint Dijkstra",
        "calc_queue_help": "ρ / (1 − ρ) / 1.0  ← M/M/1 model (service_rate = 1)",
        "calc_chart_title": "#### 📈 Sensitivity: Utilization ρ → Total Cost",
        "calc_chart_subtitle": "Observe how the queue term causes exponential blow-up as ρ → 1",
        "calc_cur_point": "Current ρ",
        "calc_yaxis": "Multi-constraint cost (dimensionless)",
        "calc_xaxis": "Link utilization ρ",
        "calc_legend_total": "Total cost",
        "calc_legend_delay": "Delay term only",
        "calc_legend_queue": "Queue term only",
        "calc_formula_expander": "📐 Full formula reference (aligned with leo_flood_demo_v3i.py)",
        "calc_formula_md": """
```python
# From multi_constraint_cost() in leo_flood_demo_v3i.py
delay_norm   = base_delay   / config.delay_norm_factor    # 10.0
queue_delay  = rho / (1 - rho) / service_rate_per_ms      # M/M/1, service_rate = 1.0
queue_norm   = queue_delay  / config.queue_norm_factor    # 5.0
usage_norm   = usage_count  / config.usage_norm_factor    # 10.0
contact_norm = isl_dist     / config.contact_norm_factor  # 10000.0

cost = (w_delay   * delay_norm   +
        w_queue   * queue_norm   +
        w_usage   * usage_norm   +
        w_contact * contact_norm)
```
""",

        # ── Resources tab ────────────────────────────────────────
        "tab_resources": "📚 Teacher Resources",
        "res_heading": "## 📚 Related Resources for Teachers",
        "res_intro": (
            "The following curated resources connect this open-source simulator with "
            "internationally recognised academic labs, technical white-papers, and teaching videos, "
            "forming a complete LEO satellite network routing teaching ecosystem.\n\n"
            "They can supplement explanations of the core logic implemented here "
            "(Dijkstra, multi-constraint optimisation, and flood routing)."
        ),
        "res_labs_heading": "### 1. University Labs & Open-Source Repositories",
        "res_labs_intro": "These labs provide theoretical foundations and advanced tools that complement this simulator.",
        "res_labs_md": """
| Project | Description | Teaching Application | Link |
|---|---|---|---|
| **ETH Zurich – Hypatia** | Dedicated LEO topology & routing simulator with packet-level delay analysis | Pairs with this simulator for deeper network-layer studies | [GitHub snkas/hypatia](https://github.com/snkas/hypatia) |
| **SatCom-TELMA MA-DRL** | Python multi-agent deep-RL routing simulator; supports Starlink, Kuiper & Iridium orbits | Use as a "classical algorithms vs. AI routing" contrast reference | [GitHub SatCom-TELMA](https://github.com/SatCom-TELMA/MA-DRL_Routing_Simulator) |
| **MIT Space Systems Lab** | Research on constellation design and federated satellite systems (FSS) | Reference for Walker Constellation theory and cross-seam ISL definitions | [MIT SSL](https://ssl.mit.edu/) |
""",
        "res_papers_heading": "### 2. Whitepapers & Technical Papers",
        "res_papers_intro": "These fill in the real-world parameter background — why Starlink and Kuiper need different routing weights.",
        "res_papers_md": """
| Paper | Value | Link |
|---|---|---|
| **Starlink Performance through the Edge Router Lens (Purdue, 2024)** | Latest empirical measurements of Starlink latency & throughput fluctuation — validates the importance of queueing delay and traffic-awareness in this simulator | [Purdue / STyGIANet](https://stygianet.cs.purdue.edu/papers/starlink-leonet2024.pdf) |
| **Analysys Mason: SpaceX Starlink & Amazon Kuiper Comparison (2024)** | Detailed bandwidth capacity, Gateway distribution, and market strategy comparison — explains the rationale behind the `kuiper-like` and `starlink-like` presets | [Analysys Mason Report](https://www.analysysmason.com/contentassets/135b1ab63a4f4ba180ce085f997dc390/analysys_mason_starlink_kuiper_connectivity_jul2024_nsi040.pdf) |
| **ITU Academy: LEO Communication Satellites Training** | Official ITU training material covering routing protocols and spectrum allocation | [ITU Academy Portal](https://academy.itu.int/training-courses/full-catalogue/low-earth-orbit-communication-satellites-and-applications-digital-economy-era-1) |
""",
        "res_videos_heading": "### 3. Recommended Teaching Videos",
        "res_videos_intro": "Ideal for classroom introductions or explaining visualisation concepts.",
        "res_videos_md": """
| Video | Core Content | Link |
|---|---|---|
| **Real Engineering — How Starlink Works** | Beautiful animations explaining ISL laser links and ground station coordination | [YouTube](https://www.youtube.com/watch?v=giQ8xEWjnLs) |
| **Mark Handley (UCL) — Using 5,000 Satellites to Network the World** | The most cited public talk on LEO routing — covers topology dynamics and packet forwarding paths | [YouTube](https://www.youtube.com/watch?v=m05abdGSOxY) |
""",
        "res_pedagogy_heading": "### 💡 Suggested Pedagogical Sequence",
        "res_pedagogy_md": """
1. **Theory introduction** — Watch **Mark Handley's** talk to understand why LEO routing is a "moving maze".
2. **Hands-on exploration** — Open the **Cost Analyzer** tab: raise `w_queue` and observe the cost curve exploding as ρ → 1.
3. **Simulation experiment** — Run the **Monte Carlo CDF**: enable Max Congestion mode and compare Static vs Multi-constraint CDFs.
4. **Advanced challenge** — Reference **STyGIANet** white-paper data and attempt to reproduce Starlink's ~15-second periodic handover latency spikes in the simulator.
5. **AI extension** — Explore **SatCom-TELMA MA-DRL** to see how deep reinforcement learning can replace the hand-tuned weight sliders.
""",
    },

    # ── Traditional Chinese ──────────────────────────────────────────────────
    "繁體中文": {
        # ── Main panel ──────────────────────────────────────────
        "main_title": "🛰️ LEO 星際網絡路由模擬器",
        "welcome_md": """
### 歡迎來到「星際快遞」調度中心！
在低軌道衛星網絡中，**數據就像快遞**，必須在數百顆衛星之間找到「最快」又「不塞車」的路徑。

**你的任務：**
- 從地面上傳點 **(Source)** 把資料送到某個遠方伺服器 **(Destination)**
- 你可以調整路由演算法的偏好：到底要**走最短距離**，還是**繞開塞車熱點**？

試試看不同設定下，哪一種策略最適合在「太空塞車」時救資料一命。
""",

        # ── Sidebar ─────────────────────────────────────────────
        "lang_label": "🌐 Language / 語言",
        "sidebar_header": "🛠️ 路由策略調度",
        "mode_label": "星座預設模式",
        "mode_help": (
            "Starlink：密集 LEO 星座，適合觀察多路徑路由\n"
            "Kuiper：強調往 Gateway 收斂\n"
            "Sparse：模擬 TinyLEO 類型的稀疏星座"
        ),
        "params_expander": "📖 參數教學",
        "params_role": "**你正在扮演「太空快遞員」的導航 AI：**",
        "params_delay": "- **延遲權重**：偏好『直線衝刺』，走幾何上比較短的路。",
        "params_queue": "- **擁塞權重**：偏好『避開塞車』，看到熱點就繞道。",
        "params_usage": "- **使用率權重**：偏好『平均分散』，避免特定衛星過勞。",
        "traffic_subheader": "🌆 流量與熱點 (Traffic / Hotspot)",
        "congestion_btn": "🔥 一鍵塞車模式",
        "congestion_warn": "已啟動『極限塞車』：大量熱點 + 接近飽和的利用率。",
        "hotspot_density_label": "Hotspot density（熱點比例）",
        "hotspot_density_help": "有多少比例的鏈路會成為高負載熱點（0 = 均勻，0.5 = 很多地方塞車）",
        "hotspot_rho_label": "Hotspot rho（熱點利用率）",
        "hotspot_rho_help": "熱點鏈路平均利用率（越接近 1，排隊延遲越可怕）",
        "weights_subheader": "🧠 路由權重設定",
        "w_delay_label": "🚀 追求極速 (w_delay)",
        "w_delay_help": "越大越偏好幾何上最短的路徑（像是直線快遞）。",
        "w_queue_label": "🚦 避開塞車 (w_queue)",
        "w_queue_help": "越大越害怕塞車，會刻意繞開高 queue / 高利用率的鏈路。",
        "w_usage_label": "🩺 平衡負載 (w_usage)",
        "w_usage_help": "越大越重視『健康檢查』，避免長期都用同一條骨幹鏈路。",
        "w_contact_label": "📡 幾何品質 (w_contact)",
        "w_contact_help": "幾何距離 / 接觸品質的權重，可用來微調對 ISL 長度的敏感度。",
        "w_gateway_label": "🏠 Gateway 偏好 (w_gateway, Kuiper only)",
        "w_gateway_help": "越大越偏好往地面 Gateway 靠近（像是總是朝『家』飛）。",
        "mc_subheader": "🎲 Monte Carlo Settings",
        "trials_label": "Trials（樣本數）",
        "trials_help": "每次模擬的隨機樣本數，越大越穩定，但計算越久。",
        "cases_subheader": "🎓 教學引導 (Tutorial Cases)",
        "case_label": "選擇教學案例",
        "case_options": ["None", "案例 1：城市擁塞", "案例 2：Sparse TinyLEO 挑戰"],
        "case_help": (
            "案例 1：密集星座 + 高熱點，觀察 Static vs Multi 差異\n"
            "案例 2：Dense vs Sparse，觀察延遲與容量變化"
        ),
        "case1_hint": (
            "- 模式建議：**Starlink (dense)**\n"
            "- 提示：把 Hotspot density 提高，看看 Multi 是否比 Static 更穩定。"
        ),
        "case2_hint": (
            "- 模式建議：**Sparse (TinyLEO-like)**\n"
            "- 提示：比較 Dense / Sparse 的 CDF，體會『星少但需求一樣多』的困難。"
        ),
        "endpoints_subheader": "📍 路徑端點選擇",
        "src_plane_label": "Source plane index m（起點所在平面）",
        "src_plane_help": "起始衛星所在的軌道面索引 m（0 ~ M-1）。",
        "src_sat_label": "Source sat index n（起點在該平面的編號）",
        "src_sat_help": "起始衛星在該軌道面的索引 n（0 ~ N-1）。",
        "dst_plane_label": "Destination plane index m（目標所在平面）",
        "dst_plane_help": "目標衛星所在的軌道面索引 m。",
        "dst_sat_label": "Destination sat index n（目標在該平面的編號）",
        "dst_sat_help": "目標衛星在該軌道面的索引 n。",
        "run_btn": "▶ Run Simulation（開始星際快遞）",
        "run_btn_help": "依照目前參數設定，對選定的 src/dst pair 進行一次 Monte Carlo 延遲模擬。",

        # ── Step 1 ───────────────────────────────────────────────
        "step1_heading": "### Step 1：基線路徑（像是三種不同的導航 App）",
        "error_unreachable": "目前的 src/dst 在此拓樸與失效設定下不可達，請調整參數或目標。",
        "metric_static_hops": "Static hops",
        "metric_la_hops": "Load-aware hops",
        "metric_mc_hops": "Multi hops",
        "topo_title": "衛星網絡路徑視覺化 (Plane vs Satellite index)",
        "src_legend": "起點 (You)",
        "dst_legend": "終點 (Server)",
        "topo_caption": "這張圖可以當作『平面版星座地圖』：三條線就是三種不同的導航建議。",
        "viz_heading": "### 🌌 星座視覺化與星座資訊",

        # ── Tabs ─────────────────────────────────────────────────
        "tab_geo": "🌐 全球衛星路徑動態視覺化",
        "tab_info": "🛰️ 星座資訊",
        "tab_tutorial": "📖 教學與說明",

        # ── Tab geo ──────────────────────────────────────────────
        "geo_info": "💡 用滑鼠拖曳旋轉地球，觀察不同策略的路徑如何跨越全球人口密集城市上空。",
        "show_static_label": "顯示 Static 路徑",
        "show_la_label": "顯示 Load-aware 路徑",
        "show_mc_label": "顯示 Multi-constraint 路徑",
        "show_topology_label": "🛰️ 顯示衛星星座拓樸（藍=active, 灰=removed）",
        "show_orbits_label": "🔵 顯示衛星軌道面",
        "geo_caption": (
            "紅色點代表全球人口密集城市（預設 Hotspot）。"
            "觀察當你調高 w_queue / w_usage 時，路徑是否刻意避開這些區域上空。"
        ),
        "globe_title": "🛰️ 全球衛星路由路徑動態視覺化",
        "orbit_legend": "衛星軌道面",
        "sat_active_legend": "衛星 (active)",
        "sat_removed_legend": "衛星 (removed)",
        "sat_all_legend": "衛星星座",
        "hotspot_legend": "交通擁擠區 (Hotspots)",
        "path_prefix": "路徑",
        "src_marker": "起始衛星 (Source)",
        "dst_marker": "目標衛星 (Destination)",

        # ── Tab info ─────────────────────────────────────────────
        "info_heading": "#### 🛰️ 星座資訊總覽",
        "info_mode": "**模式**",
        "info_sats": "**星數**",
        "info_alt": "**高度**",
        "info_incl": "**傾角**",
        "info_src": "**起點 (You)**",
        "info_dst": "**終點 (Server)**",
        "info_gw": "**Gateways**",
        "info_sparse": "**Sparse active sats**",
        "info_sparse_removed": "移除",
        "info_desc": (
            "\n這一頁可以當作『任務總覽』：\n"
            "- 全球視覺化 Tab 負責展示衛星路徑、星座拓樸與軌道面\n"
            "- 這個 Tab 負責記錄本次實驗使用的星座設定與端點\n"
            "- 教學說明 Tab 提供演算法解說與操作指引"
        ),

        # ── Step 2 ───────────────────────────────────────────────
        "step2_heading": "### Step 2：隨機流量下的延遲 CDF（誰在塞車？）",
        "step2_error": "基線路徑不可達，無法進行 Monte Carlo 模擬。",
        "step2_status": "🚚 正在模擬多種太空快遞路況（Monte Carlo）...",
        "step2_write1": "1️⃣ 隨機產生多組流量熱點與利用率分佈。",
        "step2_write2": "2️⃣ 對每一組路況，用 Static / Load-aware / Multi / Flood 計算實際延遲。",
        "step2_done": "✅ 模擬完成，開始分析結果...",
        "metric_static_avg": "平均延遲 (Static)",
        "metric_mc_avg": "平均延遲 (Multi)",
        "metric_flood_success": "Flood 成功率（封包沒迷路）",
        "metric_flood_valid": "Flood 有效樣本比例",
        "cdf_title": "Latency CDF (Static / Load-aware / Multi-constraint / Flood)",
        "cdf_x_label": "End-to-end latency (ms)",
        "flood_inf_caption": (
            "⚠️ Flood routing 有 {n}/{total} 筆試驗找不到路徑（inf），"
            "已從 CDF 圖排除。Flood CDF 僅反映成功路由的樣本。"
        ),
        "download_cdf": "📥 下載延遲 CDF 數據 CSV",
        "cost_expander": "⚖️ 成本空間 CDF（Multi vs Flood score）",
        "cost_title": "Cost-space CDF: MC vs Flood score",
        "cost_x_label": "Multi-constraint cost (score)",
        "download_score": "📥 下載成本空間 CDF 數據 CSV（Score）",
        "no_flood_score": "本次模擬尚未產生 Flood 成本空間資料。",
        "interpretation_md": """
**如何解讀這些圖？**

- 如果 Static 的 CDF 線很向右拖，而 Multi/Flood 比較靠左，代表「聰明繞路反而省時間」。
- 如果 Flood 成功率下降很多，代表在這組 cos_threshold / 熱點設定下，Flood 太『固執』，容易迷路。
""",
        "idle_info": "在左側設定參數後，按下『▶ Run Simulation』來啟動星際快遞模擬。",

        # ── Tutorial tab ─────────────────────────────────────────
        "tut_heading": "## 📖 教學指南 — LEO 星際網絡路由模擬器",
        "tut_leo_expander": "🌍 什麼是 LEO 衛星星座？",
        "tut_leo_md": """
**低地球軌道（LEO）衛星星座**由數百至數千顆衛星組成，高度通常在 500–1200 km，
衛星之間透過 **ISL（Inter-Satellite Link，星際鏈路）** 直接傳資料，無需每跳落地到地面站。

| 參數 | Starlink-like | Kuiper-like | Sparse (TinyLEO-like) |
|---|---|---|---|
| 軌道面數 M | 24 | 6 | 24（衛星稀疏） |
| 每面衛星數 N | 22 | 11 | 22（僅偶數 index 啟動） |
| 高度 | 550 km | 630 km | 550 km |
| 傾角 | 53° | 51.9° | 53° |
| 跨縫合線 ISL | ✅ | ❌ | ✅ |

本模擬器使用 **Walker-like** 均勻分佈星座，每個軌道面間距相等，
衛星沿各自軌道面均勻排列。
""",
        "tut_algo_expander": "🧭 四種路由演算法說明",
        "tut_algo_md": """
### 1. Static Dijkstra（靜態最短路徑）
- **邊權重**：傳播延遲（距離 ÷ 光速）+ 處理延遲（固定 1.5 ms）
- **優點**：計算快、路徑穩定。
- **缺點**：完全忽略即時鏈路負載，熱點時段會走進塞車區。

### 2. Load-aware Dijkstra（負載感知路由）
- **邊權重**：靜態延遲 + `λ × usage_count`（λ = lambda_weight）
- usage_count 來自歷史靜態路徑估計的鏈路使用次數。
- **優點**：會避開歷史上高使用率的鏈路。
- **缺點**：只反映歷史統計，無法應對即時突發流量。

### 3. Multi-constraint Dijkstra（多約束路由）
- **邊成本**為多個正規化指標的加權和：
```
cost = w_delay   × (base_delay / delay_norm)
     + w_queue   × (queue_delay / queue_norm)   ← 排隊延遲代理
     + w_usage   × (usage_count / usage_norm)   ← 歷史使用率
     + w_contact × (ISL距離 / contact_norm)     ← 幾何品質
     + w_gateway × (到GW距離 / contact_norm)    ← 僅 Kuiper 模式
```
- **優點**：透過調整左側欄的各項權重，彈性平衡延遲、負載、幾何等目標。
- **缺點**：仍基於靜態快照，需要人工調參。

### 4. Directed Flood（方向性洪水路由）
- **原理**：從 Source 向 Destination 方向「洪水式」擴散，
  使用 multi-constraint cost 為邊成本，並以幾何方向角 (cosine) 剪枝：
  若候選節點**離目標更遠**且**方向餘弦 < cos_threshold（預設 −0.5）**，跳過。
- **優點**：每次模擬都基於當下實際 util_map，能找到即時最優路徑。
- **缺點**：在嚴苛閾值或稀疏拓樸下有機率找不到路（顯示為 ∞）。
""",
        "tut_globe_expander": "🌐 互動地球操作說明",
        "tut_globe_md": """
### 視覺化控制
| 核取方塊 | 說明 |
|---|---|
| 顯示 Static 路徑 | 藍色虛線，幾何最短路 |
| 顯示 Load-aware 路徑 | 綠色實線，避開歷史高流量鏈路 |
| 顯示 Multi-constraint 路徑 | 橘色實線，多約束加權最優路 |
| 🛰️ 顯示衛星星座拓樸 | 藍點 = active 衛星；灰點 = Sparse 模式中被移除的衛星 |
| 🔵 顯示衛星軌道面 | 顯示各軌道平面在地球表面的投影軌跡（地面軌跡） |

### 地球互動
- **滑鼠拖曳**：旋轉地球，從不同角度觀察路徑走向
- **滾輪**：縮放
- **點擊圖例項目**：單獨顯示 / 隱藏該圖層
- **雙擊圖例項目**：僅顯示該圖層（隔離模式）

### 標記說明
- ⭐ 金星：起始衛星（Source）
- 💎 青鑽：目標衛星（Destination）
- 🔴 紅點：全球人口密集城市（Hotspot 區域）
""",
        "tut_cdf_expander": "📊 如何解讀 CDF 與 Monte Carlo 模擬？",
        "tut_cdf_md": """
**Monte Carlo 模擬流程：**
1. 隨機對每條 ISL 鏈路抽樣利用率 ρ（依 hotspot_ratio / hotspot_rho 控制分佈）
2. 對各路由策略計算此組 ρ 下的實際端對端路徑成本
3. 重複 `trials` 次，累積延遲分佈

**CDF（累積分佈函數）圖解讀：**
- X 軸：端對端延遲（ms）或多約束成本（dimensionless）
- Y 軸：累積比例（0 → 1）
- CDF 曲線越**靠左**代表該策略延遲越低（越好）
- CDF 曲線的**右尾**越長，代表高延遲情況越頻繁

**Flood CDF 特別說明：**
- 僅包含成功路由的試驗；路由失敗（∞）的次數另外顯示在圖下方的提示
- Flood 成功率顯示在頂端的指標欄

**Cost-space CDF（成本空間）：**
- 比較 Multi-constraint 的預測成本（單一值）與 Flood 每次試驗的實際多約束成本分佈
""",
        "tut_quickstart_expander": "🎮 快速上手步驟",
        "tut_quickstart_md": """
1. **選擇星座模式**（左側「星座預設模式」）
   - Starlink → 密集，觀察多路徑路由行為
   - Kuiper → Gateway 偏好，試試調高 `w_gateway`
   - Sparse → 模擬衛星數不足的場景，觀察路由繞道

2. **調整流量與熱點**
   - `Hotspot density`：熱點鏈路比例（0 = 均勻，0.5 = 大量塞車）
   - `Hotspot rho`：熱點鏈路利用率（越接近 1 排隊越嚴重）
   - 點擊 **🔥 一鍵塞車模式** 直接跳到極端情境

3. **調整路由權重**（左側 w_delay / w_queue / w_usage / w_contact）

4. **選擇起點 / 終點衛星**（Plane index m + Sat index n）

5. **按下「▶ Run Simulation」** 執行 Monte Carlo，觀察 CDF 圖

6. **切換到「全球衛星路徑動態視覺化」Tab**，勾選「衛星星座拓樸」或「衛星軌道面」，
   旋轉地球觀察路徑走向
""",
        "tut_glossary_expander": "📚 名詞解說 (Glossary)",
        "tut_glossary_md": """
| 術語 | 說明 |
|---|---|
| LEO | Low Earth Orbit，低地球軌道（高度 < 2000 km） |
| Walker Constellation | 均勻分佈的多軌道面衛星星座設計架構 |
| RAAN | Right Ascension of Ascending Node，升交點赤經，定義軌道面在空間的方位 |
| ISL | Inter-Satellite Link，星際鏈路，衛星間的直接無線電通訊連結 |
| ECI | Earth-Centered Inertial，地心慣性座標系（X/Y/Z 單位 km） |
| Propagation Delay | 傳播延遲 = 鏈路距離 ÷ 光速（≈ 299,792 km/s） |
| Processing Delay | 處理延遲，本模擬固定為 1.5 ms / hop |
| Queueing Delay | 排隊延遲，M/M/1 模型：`ρ ÷ (1 − ρ) ÷ service_rate` |
| utilization ρ | 鏈路利用率（0 = 空閒，→1 = 飽和，本模擬上限裁切至 0.98） |
| hotspot | 高利用率鏈路，模擬都市密集區上空的流量集中現象 |
| Dijkstra | 最短路徑演算法，時間複雜度 O((V + E) log V) |
| CDF | Cumulative Distribution Function，累積分佈函數 |
| Monte Carlo | 蒙地卡羅模擬：大量隨機抽樣來估計機率分佈 |
| Directed Flood | 方向性洪水路由：向目標方向擴散，以餘弦閾值剪枝 |
| Sparse / TinyLEO | 衛星數縮減的稀疏星座，參考 TinyLEO 低功耗衛星網路架構 |
| cos_threshold | Directed Flood 的方向性過濾閾值，−0.5 表示允許最多 120° 的側向繞行 |
""",

        # ── Cost Analyzer tab ────────────────────────────────────
        "tab_calculator": "🧮 路由成本分析器",
        "calc_title": "### 🧮 互動式多約束路由成本計算器",
        "calc_intro_md": """
在**多約束 Dijkstra** 中，每條 ISL 鏈路都會被以五個正規化指標的加權和評分，
演算法選擇**總成本最低**的路徑。

$$
\\text{cost} = w_{{delay}} \\cdot \\frac{{d_{{base}}}}{{10}} +
               w_{{queue}} \\cdot \\frac{{\\rho/(1-\\rho)}}{{5}} +
               w_{{usage}} \\cdot \\frac{{\\text{usage}}}{{10}} +
               w_{{contact}} \\cdot \\frac{{\\text{ISL dist}}}{{10{,}000}}
$$

調整下方的滑桿，親身感受當**利用率 ρ → 1** 時，排隊成本如何**指數爆炸**，
逼迫系統繞道避開壅塞鏈路。
""",
        "calc_weights_header": "🎯 導航權重設定（你有多在乎？）",
        "calc_params_header": "📡 鏈路當下狀況（現實環境）",
        "calc_w_delay": "速度優先權重 (w_delay)",
        "calc_w_queue": "壅塞迴避權重 (w_queue)",
        "calc_w_usage": "負載均衡權重 (w_usage)",
        "calc_w_contact": "幾何品質權重 (w_contact)",
        "calc_base_delay": "基礎傳播延遲 (ms)",
        "calc_util": "鏈路利用率 ρ",
        "calc_usage_count": "歷史使用次數（鏈路經過次數）",
        "calc_isl_dist": "ISL 距離 (km)",
        "calc_results_header": "#### 📊 即時成本分解",
        "calc_delay_score": "延遲項得分",
        "calc_queue_score": "排隊項得分",
        "calc_usage_score": "使用率項得分",
        "calc_contact_score": "幾何項得分",
        "calc_total_score": "總路由成本",
        "calc_total_help": "分數越低 → 多約束 Dijkstra 越可能選擇這條鏈路",
        "calc_queue_help": "M/M/1 模型：ρ / (1 − ρ) / 1.0（service_rate = 1）",
        "calc_chart_title": "#### 📈 靈敏度分析：利用率 ρ 對總成本的影響",
        "calc_chart_subtitle": "觀察排隊項如何在 ρ → 1 時呈指數爆炸，逼迫系統繞道",
        "calc_cur_point": "當前設定點",
        "calc_yaxis": "多約束總成本（無量綱）",
        "calc_xaxis": "鏈路利用率 ρ",
        "calc_legend_total": "總成本",
        "calc_legend_delay": "僅延遲項",
        "calc_legend_queue": "僅排隊項",
        "calc_formula_expander": "📐 完整公式對照（對齊 leo_flood_demo_v3i.py）",
        "calc_formula_md": """
```python
# 來自 leo_flood_demo_v3i.py 的 multi_constraint_cost()
delay_norm   = base_delay   / config.delay_norm_factor    # 10.0
queue_delay  = rho / (1 - rho) / service_rate_per_ms      # M/M/1, service_rate = 1.0
queue_norm   = queue_delay  / config.queue_norm_factor    # 5.0
usage_norm   = usage_count  / config.usage_norm_factor    # 10.0
contact_norm = isl_dist     / config.contact_norm_factor  # 10000.0

cost = (w_delay   * delay_norm   +
        w_queue   * queue_norm   +
        w_usage   * usage_norm   +
        w_contact * contact_norm)
```
""",

        # ── Resources tab ────────────────────────────────────────
        "tab_resources": "📚 教師延伸資源",
        "res_heading": "## 📚 教師延伸資源（Related Resources for Teachers）",
        "res_intro": (
            "以下整理將本開源專案與國際知名學術實驗室、技術白皮書及教學影片結合，"
            "建構出完整的「LEO 衛星網絡路由」教學體系。\n\n"
            "這些資源可輔助解釋模擬器中的核心邏輯（Dijkstra、多約束優化與洪水路由算法）。"
        ),
        "res_labs_heading": "### 1. 學術實驗室與開源專案",
        "res_labs_intro": "這些實驗室提供了與本模擬器（Python/Streamlit）相輔相成的理論基礎與進階工具。",
        "res_labs_md": """
| 專案 | 資源內容 | 教學應用 | 連結 |
|---|---|---|---|
| **ETH Zurich – Hypatia 模擬器** | 專門研究 LEO 網路拓樸與路由的封包層模擬器 | 與本互動模擬器結合，提供更深層的網路封包延遲分析 | [GitHub snkas/hypatia](https://github.com/snkas/hypatia) |
| **SatCom-TELMA MA-DRL** | 基於 Python 的多代理人強化學習（DRL）路由模擬器，支援 Starlink、Kuiper 與 Iridium 軌道 | 作為「傳統算法 vs. AI 智慧路由」的對比參考 | [GitHub SatCom-TELMA](https://github.com/SatCom-TELMA/MA-DRL_Routing_Simulator) |
| **MIT Space Systems Lab** | 研究衛星星座設計與聯邦衛星系統（FSS） | 參考 Walker Constellation 與跨縫合線（Cross-seam ISL）的理論定義 | [MIT SSL](https://ssl.mit.edu/) |
""",
        "res_papers_heading": "### 2. 技術白皮書與深度分析",
        "res_papers_intro": "填補模擬器參數背景：為什麼 Starlink 和 Kuiper 需要不同的路由權重？",
        "res_papers_md": """
| 白皮書 | 教學價值 | 連結 |
|---|---|---|
| **Starlink Performance through the Edge Router Lens（Purdue, 2024）** | 最新實測報告，分析 Starlink 延遲與吞吐量波動，驗證本模擬器加入「排隊延遲」的必要性 | [Purdue / STyGIANet](https://stygianet.cs.purdue.edu/papers/starlink-leonet2024.pdf) |
| **Analysys Mason：SpaceX Starlink vs. Amazon Kuiper 對比分析（2024）** | 詳細對比頻寬容量、Gateway 分佈與市場策略，解釋模擬器中 `kuiper-like` 與 `starlink-like` 預設參數的設計依據 | [Analysys Mason](https://www.analysysmason.com/contentassets/135b1ab63a4f4ba180ce085f997dc390/analysys_mason_starlink_kuiper_connectivity_jul2024_nsi040.pdf) |
| **ITU Academy：LEO 通訊衛星培訓教材** | 國際電信聯盟官方教材，涵蓋路由協議與頻譜分配 | [ITU Academy](https://academy.itu.int/training-courses/full-catalogue/low-earth-orbit-communication-satellites-and-applications-digital-economy-era-1) |
""",
        "res_videos_heading": "### 3. 精選教學影片",
        "res_videos_intro": "適合在課堂開場或解釋視覺化概念時使用。",
        "res_videos_md": """
| 影片 | 核心內容 | 連結 |
|---|---|---|
| **Real Engineering — How Starlink Works** | 以精美動畫解釋星際雷射鏈路（ISL）與地面站協作 | [YouTube](https://www.youtube.com/watch?v=giQ8xEWjnLs) |
| **Mark Handley（UCL）— 用 5,000 顆衛星連結世界** | LEO 路由領域最經典公開演講，深入探討網路拓樸與封包傳輸路徑 | [YouTube](https://www.youtube.com/watch?v=m05abdGSOxY) |
""",
        "res_pedagogy_heading": "### 💡 教學建議：如何結合本開源模擬器？",
        "res_pedagogy_md": """
1. **理論引入** — 先觀看 **Mark Handley** 的影片，理解為什麼 LEO 路由是一個「會動的迷宮」。
2. **實作體驗** — 開啟 **路由成本分析器** Tab，調高 `w_queue`，觀察 ρ → 1 時成本曲線如何指數爆炸。
3. **模擬實驗** — 執行 **Monte Carlo CDF**：啟動「一鍵塞車模式」，比較 Static vs Multi-constraint 的 CDF 差異。
4. **進階挑戰** — 參考 **STyGIANet** 白皮書的實測數據，嘗試在模擬器中重現 Starlink 約 15 秒週期性切換的延遲抖動。
5. **AI 延伸** — 探索 **SatCom-TELMA MA-DRL**，了解深度強化學習如何取代人工調整的權重滑桿。
""",
    },
}

# ============================================================
# Hotspot: cities with population > 4 million
# ============================================================

HOTSPOT_CITIES_GLOBAL = [
    ("Tokyo", "Japan", 37194000, 35.6764, 139.6500),
    ("Delhi", "India", 33807000, 28.6139, 77.2090),
    ("Shanghai", "China", 29867000, 31.2304, 121.4737),
    ("Dhaka", "Bangladesh", 23936000, 23.8103, 90.4125),
    ("Sao Paulo", "Brazil", 22722000, -23.5505, -46.6333),
    ("Mexico City", "Mexico", 22505000, 19.4326, -99.1332),
    ("Cairo", "Egypt", 22623000, 30.0444, 31.2357),
    ("Beijing", "China", 22189000, 39.9042, 116.4074),
    ("Mumbai", "India", 21673000, 19.0760, 72.8777),
    ("Osaka", "Japan", 19013000, 34.6937, 135.5023),
    ("New York City", "USA", 18970000, 40.7128, -74.0060),
    ("Karachi", "Pakistan", 20382000, 24.8607, 67.0011),
    ("Chongqing", "China", 17774000, 29.5630, 106.5516),
    ("Istanbul", "Turkey", 16047000, 41.0082, 28.9784),
    ("Kinshasa", "DR Congo", 17032000, -4.4419, 15.2663),
    ("Lagos", "Nigeria", 16536000, 6.5244, 3.3792),
    ("Buenos Aires", "Argentina", 15624000, -34.6037, -58.3816),
    ("Manila", "Philippines", 14942000, 14.5995, 120.9842),
    ("Guangzhou", "China", 14575000, 23.1291, 113.2644),
    ("Lahore", "Pakistan", 14400000, 31.5204, 74.3587),
    ("Rio de Janeiro", "Brazil", 13824000, -22.9068, -43.1729),
    ("Shenzhen", "China", 13030000, 22.5431, 114.0579),
    ("Moscow", "Russia", 12712000, 55.7558, 37.6173),
    ("Bangalore", "India", 13608000, 12.9716, 77.5946),
    ("Paris", "France", 11277000, 48.8566, 2.3522),
    ("Bogota", "Colombia", 11658000, 4.7110, -74.0721),
    ("Jakarta", "Indonesia", 11350000, -6.2088, 106.8456),
    ("Lima", "Peru", 11384000, -12.0464, -77.0428),
    ("Bangkok", "Thailand", 11234000, 13.7563, 100.5018),
    ("Seoul", "South Korea", 9670000, 37.5665, 126.9780),
    ("London", "UK", 9748000, 51.5072, -0.1276),
    ("Tehran", "Iran", 9610000, 35.6892, 51.3890),
    ("Ho Chi Minh City", "Vietnam", 9320000, 10.7765, 106.7009),
    ("Luanda", "Angola", 9651000, -8.8390, 13.2894),
    ("Chicago", "USA", 8937000, 41.8781, -87.6298),
    ("Kuala Lumpur", "Malaysia", 8620000, 3.1390, 101.6869),
    ("Hong Kong", "China", 7490000, 22.3193, 114.1694),
    ("Riyadh", "Saudi Arabia", 7680000, 24.7136, 46.6753),
    ("Ahmedabad", "India", 8670000, 23.0225, 72.5714),
    ("Santiago", "Chile", 6930000, -33.4489, -70.6693),
    ("Baghdad", "Iraq", 7711000, 33.3152, 44.3661),
    ("Madrid", "Spain", 6783000, 40.4168, -3.7038),
    ("Toronto", "Canada", 6431000, 43.6532, -79.3832),
    ("Belo Horizonte", "Brazil", 6250000, -19.9167, -43.9345),
    ("Singapore", "Singapore", 5910000, 1.3521, 103.8198),
    ("Johannesburg", "South Africa", 6324000, -26.2041, 28.0473),
    ("Dar es Salaam", "Tanzania", 8160000, -6.7924, 39.2083),
    ("Surat", "India", 8065000, 21.1702, 72.8311),
    ("Alexandria", "Egypt", 5696000, 31.2001, 29.9187),
    ("Saint Petersburg", "Russia", 5561000, 59.9311, 30.3609),
    ("Yangon", "Myanmar", 5620000, 16.8661, 96.1951),
    ("Sydney", "Australia", 5185000, -33.8688, 151.2093),
    ("Guadalajara", "Mexico", 5500000, 20.6597, -103.3496),
    ("Barcelona", "Spain", 5700000, 41.3851, 2.1734),
    ("Ankara", "Turkey", 5500000, 39.9334, 32.8597),
    ("Addis Ababa", "Ethiopia", 5700000, 9.0192, 38.7469),
    ("Nairobi", "Kenya", 5500000, -1.2921, 36.8219),
    ("Melbourne", "Australia", 5030000, -37.8136, 144.9631),
    ("Abidjan", "Ivory Coast", 5680000, 5.3600, -4.0083),
    ("Khartoum", "Sudan", 6340000, 15.5007, 32.5599),
    ("Atlanta", "USA", 6300000, 33.7490, -84.3880),
    ("Miami", "USA", 6200000, 25.7617, -80.1918),
    ("Houston", "USA", 6700000, 29.7604, -95.3698),
    ("Dallas", "USA", 6500000, 32.7767, -96.7970),
    ("Washington DC", "USA", 5480000, 38.9072, -77.0369),
    ("Philadelphia", "USA", 5750000, 39.9526, -75.1652),
    ("Berlin", "Germany", 4850000, 52.5200, 13.4050),
    ("Milan", "Italy", 4350000, 45.4642, 9.1900),
    ("Rome", "Italy", 4330000, 41.9028, 12.4964),
    ("Montreal", "Canada", 4300000, 45.5017, -73.5673),
    ("Guayaquil", "Ecuador", 4100000, -2.1708, -79.9224),
    ("Algiers", "Algeria", 4500000, 36.7538, 3.0588),
    ("Busan", "South Korea", 4050000, 35.1796, 129.0756),
    ("Casablanca", "Morocco", 4300000, 33.5731, -7.5898),
    ("Kabul", "Afghanistan", 4600000, 34.5553, 69.2075),
    ("Medellin", "Colombia", 4050000, 6.2442, -75.5812),
    ("Tel Aviv", "Israel", 4400000, 32.0853, 34.7818),
    ("Fukuoka", "Japan", 4000000, 33.5904, 130.4017),
    ("New Taipei City", "Taiwan", 4020000, 25.0120, 121.4657),
]


def get_hotspot_latlon_list():
    return [(lat, lon) for (_, _, _, lat, lon) in HOTSPOT_CITIES_GLOBAL]


# ============================================================
# Cache helpers
# ============================================================

@st.cache_resource
def get_constellation(mode: str):
    if "Starlink" in mode or "Sparse" in mode:
        preset = STARLINK_LIKE
        M, N = preset.M, preset.N
        altitude_km = preset.altitude_km
        inclination_deg = preset.inclination_deg
        allow_cross_seam = True
        gateways = None
    else:
        preset_k = KUIPER_LIKE
        M, N = preset_k.M, preset_k.N
        altitude_km = preset_k.altitude_km
        inclination_deg = preset_k.inclination_deg
        allow_cross_seam = False
        gateways = preset_k.gateways
        preset = preset_k

    const = WalkerConstellation(
        M=M, N=N,
        altitude_km=altitude_km,
        inclination_deg=inclination_deg,
        allow_cross_seam=allow_cross_seam,
        processing_delay_ms=1.5,
    )
    return const, gateways, preset


@st.cache_data
def get_usage_map_cached(mode: str, src: tuple, dst: tuple, failed: frozenset):
    constellation, _, _ = get_constellation(mode)
    return estimate_link_usage(
        constellation,
        sd_pairs=[(src, dst)],
        trials=200,
        seed=101,
        failed=set(failed),
    )


# ============================================================
# Interactive globe visualization
# ============================================================

def plot_interactive_map(
    constellation,
    paths_dict,
    src_node,
    dst_node,
    T: dict,
    hotspot_list=None,
    t: float = 0.0,
    show_topology: bool = False,
    show_orbits: bool = False,
    failed_set=None,
):
    fig = go.Figure()

    # 1. Orbital plane ground tracks
    if show_orbits:
        n_pts = 200
        for m_orb in range(constellation.M):
            raan = 2 * math.pi * m_orb / constellation.M
            lats_orb: list = []
            lons_orb: list = []
            prev_lon_orb = None
            for i in range(n_pts + 1):
                u = 2 * math.pi * i / n_pts
                r = constellation.r
                x = r * (math.cos(raan) * math.cos(u)
                         - math.sin(raan) * math.sin(u) * math.cos(constellation.inclination))
                y = r * (math.sin(raan) * math.cos(u)
                         + math.cos(raan) * math.sin(u) * math.cos(constellation.inclination))
                z = r * math.sin(u) * math.sin(constellation.inclination)
                lat_o = math.degrees(math.asin(z / r))
                lon_o = math.degrees(math.atan2(y, x))
                if prev_lon_orb is not None and abs(lon_o - prev_lon_orb) > 180:
                    lats_orb.append(None)
                    lons_orb.append(None)
                lats_orb.append(lat_o)
                lons_orb.append(lon_o)
                prev_lon_orb = lon_o
            fig.add_trace(go.Scattergeo(
                lat=lats_orb, lon=lons_orb,
                mode="lines",
                line=dict(color="rgba(150, 80, 220, 0.45)", width=2.5),
                name=T["orbit_legend"],
                showlegend=(m_orb == 0),
                legendgroup="orbits",
                hoverinfo="none",
            ))

    # 2. Satellite constellation dots
    if show_topology:
        active_lats, active_lons, active_hover = [], [], []
        removed_lats, removed_lons, removed_hover = [], [], []
        for m_idx in range(constellation.M):
            for n_idx in range(constellation.N):
                lat, lon = constellation.get_sat_lat_lon(m_idx, n_idx, t=t)
                node = (m_idx, n_idx)
                if failed_set and node in failed_set:
                    removed_lats.append(lat)
                    removed_lons.append(lon)
                    removed_hover.append(f"m={m_idx}, n={n_idx} (removed)")
                else:
                    active_lats.append(lat)
                    active_lons.append(lon)
                    active_hover.append(f"m={m_idx}, n={n_idx} (active)")
        if active_lats:
            fig.add_trace(go.Scattergeo(
                lat=active_lats, lon=active_lons,
                mode="markers",
                marker=dict(size=6, color="royalblue", opacity=0.7),
                name=T["sat_active_legend"],
                text=active_hover,
                hovertemplate="%{text}<extra></extra>",
            ))
        if removed_lats:
            fig.add_trace(go.Scattergeo(
                lat=removed_lats, lon=removed_lons,
                mode="markers",
                marker=dict(size=6, color="lightgrey", opacity=0.5),
                name=T["sat_removed_legend"],
                text=removed_hover,
                hovertemplate="%{text}<extra></extra>",
            ))
    else:
        all_lats, all_lons = [], []
        for m_idx in range(constellation.M):
            for n_idx in range(constellation.N):
                lat, lon = constellation.get_sat_lat_lon(m_idx, n_idx, t=t)
                all_lats.append(lat)
                all_lons.append(lon)
        fig.add_trace(go.Scattergeo(
            lat=all_lats, lon=all_lons,
            mode="markers",
            marker=dict(size=2, color="gray", opacity=0.3),
            name=T["sat_all_legend"],
            hoverinfo="none",
        ))

    # 3. Hotspot cities
    if hotspot_list:
        hs_lats = [h[0] for h in hotspot_list]
        hs_lons = [h[1] for h in hotspot_list]
        fig.add_trace(go.Scattergeo(
            lat=hs_lats, lon=hs_lons,
            mode="markers",
            marker=dict(size=8, color="red", opacity=0.7, symbol="circle"),
            name=T["hotspot_legend"],
        ))

    # 4. Routing paths
    path_styles = {
        "Static":           dict(color="blue",   width=3, dash="dot"),
        "Load-aware":       dict(color="green",  width=4, dash="solid"),
        "Multi-constraint": dict(color="orange", width=5, dash="solid"),
    }
    for name, path in paths_dict.items():
        if not path:
            continue
        p_lats, p_lons = [], []
        for node in path:
            lat, lon = constellation.get_sat_lat_lon(node[0], node[1], t=t)
            p_lats.append(lat)
            p_lons.append(lon)
        fig.add_trace(go.Scattergeo(
            lat=p_lats, lon=p_lons,
            mode="lines+markers",
            line=path_styles.get(name, dict(color="black", width=2)),
            marker=dict(size=5),
            name=f"{T['path_prefix']}: {name}",
        ))

    # 5. Source / destination markers
    src_lat, src_lon = constellation.get_sat_lat_lon(src_node[0], src_node[1], t=t)
    dst_lat, dst_lon = constellation.get_sat_lat_lon(dst_node[0], dst_node[1], t=t)
    fig.add_trace(go.Scattergeo(
        lat=[src_lat], lon=[src_lon],
        mode="markers",
        marker=dict(size=14, color="gold", symbol="star"),
        name=T["src_marker"],
    ))
    fig.add_trace(go.Scattergeo(
        lat=[dst_lat], lon=[dst_lon],
        mode="markers",
        marker=dict(size=12, color="cyan", symbol="diamond"),
        name=T["dst_marker"],
    ))

    fig.update_layout(
        title=T["globe_title"],
        showlegend=True,
        paper_bgcolor="#e6fcfc",
        geo=dict(
            projection_type="orthographic",
            projection_scale=0.6,
            showland=True,   landcolor="rgb(235, 235, 220)",
            showocean=True,  oceancolor="rgb(20, 80, 160)",
            showcountries=True,
            bgcolor="#e6fcfc",
            lonaxis_range=[-180, 180],
            lataxis_range=[-90, 90],
        ),
        margin=dict(l=10, r=10, t=40, b=10),
        width=900,
        height=900,
    )
    return fig


# ============================================================
# Cost Analyzer (tab_calculator)
# ============================================================

def render_cost_analyzer(T: dict) -> None:
    """Interactive M/M/1 multi-constraint cost calculator, aligned with leo_flood_demo_v3i.py."""
    st.markdown(T["calc_title"])
    st.markdown(T["calc_intro_md"])

    # ── Two-column layout ────────────────────────────────────────
    col_w, col_p = st.columns(2)

    with col_w:
        st.info(T["calc_weights_header"])
        cw_delay   = st.slider(T["calc_w_delay"],   0.0, 2.0, 1.0, 0.1, key="calc_w_delay")
        cw_queue   = st.slider(T["calc_w_queue"],   0.0, 2.0, 0.5, 0.1, key="calc_w_queue")
        cw_usage   = st.slider(T["calc_w_usage"],   0.0, 2.0, 0.5, 0.1, key="calc_w_usage")
        cw_contact = st.slider(T["calc_w_contact"], 0.0, 2.0, 0.1, 0.1, key="calc_w_contact")

    with col_p:
        st.info(T["calc_params_header"])
        c_base_delay  = st.slider(T["calc_base_delay"],  5.0,  30.0,  15.0, 1.0,  key="calc_base_delay")
        c_util        = st.slider(T["calc_util"],        0.0,   0.98,  0.80, 0.01, key="calc_util")
        c_usage_count = st.slider(T["calc_usage_count"], 0.0,  20.0,   2.0, 0.5,  key="calc_usage_count")
        c_isl_dist    = st.slider(T["calc_isl_dist"],    500.0, 5000.0, 1500.0, 50.0, key="calc_isl_dist")

    # ── Core calculation — identical to multi_constraint_cost() ──
    delay_norm_factor   = 10.0
    queue_norm_factor   = 5.0
    usage_norm_factor   = 10.0
    contact_norm_factor = 10000.0

    delay_norm   = c_base_delay  / delay_norm_factor
    rho          = max(0.0, min(0.98, c_util))
    queue_delay  = rho / (1.0 - rho)           # M/M/1, service_rate_per_ms = 1.0
    queue_norm   = queue_delay / queue_norm_factor
    usage_norm   = c_usage_count / usage_norm_factor
    contact_norm = c_isl_dist / contact_norm_factor

    term_delay   = cw_delay   * delay_norm
    term_queue   = cw_queue   * queue_norm
    term_usage   = cw_usage   * usage_norm
    term_contact = cw_contact * contact_norm
    total_cost   = term_delay + term_queue + term_usage + term_contact

    # ── Metric display ────────────────────────────────────────────
    st.markdown(T["calc_results_header"])
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric(T["calc_delay_score"],   f"{term_delay:.3f}",
              help=f"{cw_delay} × ({c_base_delay:.1f} / {delay_norm_factor})")
    c2.metric(T["calc_queue_score"],   f"{term_queue:.3f}",
              help=T["calc_queue_help"] + f"\n= {queue_delay:.3f} ms  →  /{queue_norm_factor} = {queue_norm:.3f}")
    c3.metric(T["calc_usage_score"],   f"{term_usage:.3f}",
              help=f"{cw_usage} × ({c_usage_count:.1f} / {usage_norm_factor})")
    c4.metric(T["calc_contact_score"], f"{term_contact:.3f}",
              help=f"{cw_contact} × ({c_isl_dist:.0f} / {contact_norm_factor})")
    c5.metric(T["calc_total_score"],   f"{total_cost:.3f}",
              help=T["calc_total_help"])

    st.markdown("---")

    # ── Sensitivity curve: ρ vs total cost ───────────────────────
    st.markdown(T["calc_chart_title"])
    st.caption(T["calc_chart_subtitle"])

    rho_arr       = np.linspace(0.0, 0.98, 200)
    q_arr         = rho_arr / (1.0 - rho_arr)
    total_arr     = (term_delay                                  # delay term is rho-independent
                     + cw_queue   * (q_arr / queue_norm_factor)
                     + term_usage                                # usage term is rho-independent
                     + term_contact)                             # contact term is rho-independent
    delay_arr     = np.full_like(rho_arr, term_delay)
    queue_only    = cw_queue * (q_arr / queue_norm_factor)

    df_sens = pd.DataFrame({
        "rho":                    rho_arr,
        T["calc_legend_total"]:   total_arr,
        T["calc_legend_delay"]:   delay_arr,
        T["calc_legend_queue"]:   queue_only,
    })
    df_melt = df_sens.melt(id_vars="rho", var_name="Series", value_name=T["calc_yaxis"])

    fig_sens = px.line(
        df_melt, x="rho", y=T["calc_yaxis"], color="Series",
        labels={"rho": T["calc_xaxis"]},
        color_discrete_map={
            T["calc_legend_total"]: "#e07b00",
            T["calc_legend_delay"]: "#1a6bbf",
            T["calc_legend_queue"]: "#d62728",
        },
    )
    # Mark current operating point
    fig_sens.add_scatter(
        x=[rho], y=[total_cost],
        mode="markers+text",
        marker=dict(color="red", size=14, symbol="circle"),
        text=[f" {T['calc_cur_point']} (ρ={rho:.2f}, cost={total_cost:.3f})"],
        textposition="top right",
        name=T["calc_cur_point"],
        showlegend=True,
    )
    y_max = max(10.0, total_cost * 1.5)
    fig_sens.update_layout(
        yaxis_range=[0, y_max],
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_sens, use_container_width=True)

    # ── Formula reference ─────────────────────────────────────────
    with st.expander(T["calc_formula_expander"], expanded=False):
        st.markdown(T["calc_formula_md"])


# ============================================================
# Language selector (top of sidebar, persists via session_state)
# ============================================================

lang = st.sidebar.radio(
    "🌐 Language / 語言",
    ["EN", "繁體中文"],
    horizontal=True,
    key="lang",
)
T = LANG[lang]

# ============================================================
# Main title & welcome
# ============================================================

st.title(T["main_title"])
st.markdown(T["welcome_md"])

# ============================================================
# Sidebar — routing controls
# ============================================================

st.sidebar.header(T["sidebar_header"])

mode = st.sidebar.selectbox(
    T["mode_label"],
    ["Starlink (dense)", "Kuiper", "Sparse (TinyLEO-like)"],
    help=T["mode_help"],
)

with st.sidebar.expander(T["params_expander"], expanded=True):
    st.write(T["params_role"])
    st.write(T["params_delay"])
    st.write(T["params_queue"])
    st.write(T["params_usage"])

# ── Traffic / Hotspot ────────────────────────────────────────
st.sidebar.subheader(T["traffic_subheader"])

if "hotspot_ratio" not in st.session_state:
    st.session_state["hotspot_ratio"] = 0.30
if "hotspot_rho" not in st.session_state:
    st.session_state["hotspot_rho"] = 0.95

if st.sidebar.button(T["congestion_btn"]):
    st.session_state["hotspot_ratio"] = 0.5
    st.session_state["hotspot_rho"] = 0.99
    st.sidebar.warning(T["congestion_warn"])

hotspot_ratio = st.sidebar.slider(
    T["hotspot_density_label"],
    0.0, 0.5, step=0.01,
    key="hotspot_ratio",
    help=T["hotspot_density_help"],
)
hotspot_rho = st.sidebar.slider(
    T["hotspot_rho_label"],
    0.5, 0.99, step=0.01,
    key="hotspot_rho",
    help=T["hotspot_rho_help"],
)

# ── Routing weights ──────────────────────────────────────────
st.sidebar.subheader(T["weights_subheader"])

w_delay = st.sidebar.slider(T["w_delay_label"], 0.0, 2.0, 1.0, 0.1, help=T["w_delay_help"])
w_queue = st.sidebar.slider(T["w_queue_label"], 0.0, 2.0, 0.5, 0.1, help=T["w_queue_help"])
w_usage = st.sidebar.slider(T["w_usage_label"], 0.0, 2.0, 0.5, 0.1, help=T["w_usage_help"])
w_contact = st.sidebar.slider(T["w_contact_label"], 0.0, 2.0, 0.1, 0.1, help=T["w_contact_help"])

if "Kuiper" in mode:
    w_gateway = st.sidebar.slider(T["w_gateway_label"], 0.0, 2.0, 1.0, 0.1, help=T["w_gateway_help"])
else:
    w_gateway = 0.0

# ── Monte Carlo ──────────────────────────────────────────────
st.sidebar.subheader(T["mc_subheader"])
trials = st.sidebar.slider(T["trials_label"], 50, 1000, 200, 50, help=T["trials_help"])

# ── Tutorial cases ───────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.subheader(T["cases_subheader"])

case_options = T["case_options"]
case_idx = st.sidebar.selectbox(
    T["case_label"],
    options=range(len(case_options)),
    format_func=lambda i: case_options[i],
    key="case_idx",
    help=T["case_help"],
)
if case_idx == 1:
    st.sidebar.markdown(T["case1_hint"])
elif case_idx == 2:
    st.sidebar.markdown(T["case2_hint"])

# ── Path endpoints ───────────────────────────────────────────
constellation, gateways, preset = get_constellation(mode)
M, N = constellation.M, constellation.N
altitude_km = constellation.altitude
inclination_deg = constellation.inclination_deg

st.sidebar.subheader(T["endpoints_subheader"])

src_plane = st.sidebar.number_input(
    T["src_plane_label"], min_value=0, max_value=M - 1, value=0, step=1,
    help=T["src_plane_help"],
)
src_sat = st.sidebar.number_input(
    T["src_sat_label"], min_value=0, max_value=N - 1, value=0, step=1,
    help=T["src_sat_help"],
)
dst_plane = st.sidebar.number_input(
    T["dst_plane_label"], min_value=0, max_value=M - 1, value=M // 2, step=1,
    help=T["dst_plane_help"],
)
dst_sat = st.sidebar.number_input(
    T["dst_sat_label"], min_value=0, max_value=N - 1, value=N // 2, step=1,
    help=T["dst_sat_help"],
)

src = (int(src_plane), int(src_sat))
dst = (int(dst_plane), int(dst_sat))

if "Sparse" in mode:
    sparse_failed_base = build_sparse_active_set(
        constellation, plane_stride=1, sat_stride=2, must_keep=[src, dst],
    )
    dst = find_reachable_dst(constellation, src, sparse_failed_base) or dst
    base_failed_for_routing = sparse_failed_base
else:
    sparse_failed_base = set()
    base_failed_for_routing = None

if "Starlink" in mode or "Sparse" in mode:
    config = RoutingConfig(
        w_delay=w_delay, w_queue=w_queue, w_usage=w_usage, w_contact=w_contact,
        w_gateway=0.0, gateways=None, node_to_gw_dist=None,
        delay_norm_factor=10.0, queue_norm_factor=5.0,
        usage_norm_factor=10.0, contact_norm_factor=10000.0,
        service_rate_per_ms=1.0, use_queue_proxy_in_multi=True,
    )
else:
    config = RoutingConfig(
        w_delay=w_delay, w_queue=w_queue, w_usage=w_usage, w_contact=w_contact,
        w_gateway=w_gateway, gateways=gateways, node_to_gw_dist=None,
        delay_norm_factor=10.0, queue_norm_factor=5.0,
        usage_norm_factor=10.0, contact_norm_factor=10000.0,
        service_rate_per_ms=1.0, use_queue_proxy_in_multi=True,
    )

run_button = st.sidebar.button(T["run_btn"], help=T["run_btn_help"])

# ============================================================
# Step 1 — Baseline paths
# ============================================================

st.markdown(T["step1_heading"])

failed_frozen = frozenset(base_failed_for_routing) if base_failed_for_routing else frozenset()
usage_map = get_usage_map_cached(mode, src, dst, failed_frozen)

static_path, static_cost = dijkstra_static(constellation, src, dst, failed=base_failed_for_routing)
la_path, la_cost = dijkstra_load_aware(
    constellation, src, dst, usage_map, lambda_weight=1.0, failed=base_failed_for_routing,
)
mc_path, mc_cost = dijkstra_multi(
    constellation, src, dst, config=config,
    util_map=None, usage_map=usage_map, failed=base_failed_for_routing,
)

if static_path is None or la_path is None or mc_path is None:
    st.error(T["error_unreachable"])
else:
    def path_to_df(path, name: str):
        return pd.DataFrame({
            "hop": list(range(len(path))),
            "plane": [p[0] for p in path],
            "sat":   [p[1] for p in path],
            "policy": name,
        })

    df_paths = pd.concat(
        [path_to_df(static_path, "Static"),
         path_to_df(la_path,     "Load-aware"),
         path_to_df(mc_path,     "Multi-constraint")],
        ignore_index=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric(T["metric_static_hops"], len(static_path) - 1)
    c2.metric(T["metric_la_hops"],     len(la_path) - 1)
    c3.metric(T["metric_mc_hops"],     len(mc_path) - 1)

    # 2-D plane-sat grid chart
    nodes = constellation.all_nodes()
    df_nodes = pd.DataFrame([{"plane": m, "sat": n} for m, n in nodes])
    fig_topo = px.scatter(
        df_nodes, x="plane", y="sat", opacity=0.2,
        title=T["topo_title"],
    )
    colors = {"Static": "blue", "Load-aware": "green", "Multi-constraint": "orange"}
    for name, path in {"Static": static_path, "Load-aware": la_path, "Multi-constraint": mc_path}.items():
        if path:
            fig_topo.add_scatter(
                x=[n[0] for n in path], y=[n[1] for n in path],
                name=name, mode="lines+markers",
                line=dict(color=colors.get(name, "gray"), width=4),
            )
    fig_topo.add_scatter(
        x=[src[0]], y=[src[1]], name=T["src_legend"],
        mode="markers", marker=dict(size=14, symbol="star", color="gold"),
    )
    fig_topo.add_scatter(
        x=[dst[0]], y=[dst[1]], name=T["dst_legend"],
        mode="markers", marker=dict(size=12, symbol="circle", color="black"),
    )
    fig_topo.update_layout(xaxis_title="Plane index", yaxis_title="Satellite index in plane")
    st.plotly_chart(fig_topo, width="stretch")
    st.caption(T["topo_caption"])

    # ── Tabs ────────────────────────────────────────────────
    st.markdown(T["viz_heading"])

    tab_geo, tab_info, tab_tutorial, tab_calculator, tab_resources = st.tabs([
        T["tab_geo"], T["tab_info"], T["tab_tutorial"], T["tab_calculator"], T["tab_resources"],
    ])

    # ── Globe tab ────────────────────────────────────────────
    with tab_geo:
        st.info(T["geo_info"])

        col_path, col_topo = st.columns(2)
        with col_path:
            show_static   = st.checkbox(T["show_static_label"], value=True,  key="show_static_geo")
            show_la       = st.checkbox(T["show_la_label"],     value=True,  key="show_la_geo")
            show_mc       = st.checkbox(T["show_mc_label"],     value=True,  key="show_mc_geo")
        with col_topo:
            show_topology = st.checkbox(T["show_topology_label"], value=False, key="show_topology_geo")
            show_orbits   = st.checkbox(T["show_orbits_label"],   value=False, key="show_orbits_geo")

        paths_to_plot = {}
        if show_static: paths_to_plot["Static"]           = static_path
        if show_la:     paths_to_plot["Load-aware"]       = la_path
        if show_mc:     paths_to_plot["Multi-constraint"] = mc_path

        fig_map = plot_interactive_map(
            constellation, paths_to_plot,
            src_node=src, dst_node=dst,
            T=T,
            hotspot_list=get_hotspot_latlon_list(),
            t=0.0,
            show_topology=show_topology,
            show_orbits=show_orbits,
            failed_set=base_failed_for_routing,
        )
        st.plotly_chart(fig_map, width="stretch")
        st.caption(T["geo_caption"])

    # ── Info tab ─────────────────────────────────────────────
    with tab_info:
        st.markdown(T["info_heading"])
        st.markdown(f"- {T['info_mode']}: `{mode}`")
        st.markdown(f"- {T['info_sats']}: {M} planes × {N} sats/plane = `{M * N}` sats")
        st.markdown(f"- {T['info_alt']}: `{altitude_km:.1f} km`")
        st.markdown(f"- {T['info_incl']}: `{inclination_deg:.1f}°`")
        st.markdown(f"- {T['info_src']}: `{src}`")
        st.markdown(f"- {T['info_dst']}: `{dst}`")
        st.markdown(f"- {T['info_gw']}: `{gateways}`")
        if "Sparse" in mode:
            active_count = M * N - len(sparse_failed_base)
            st.markdown(
                f"- {T['info_sparse']}: `{active_count}`"
                f"（{T['info_sparse_removed']} {len(sparse_failed_base)}）"
            )
        st.markdown(T["info_desc"])

    # ── Tutorial tab ─────────────────────────────────────────
    with tab_tutorial:
        st.markdown(T["tut_heading"])

        with st.expander(T["tut_leo_expander"], expanded=True):
            st.markdown(T["tut_leo_md"])

        with st.expander(T["tut_algo_expander"]):
            st.markdown(T["tut_algo_md"])

        with st.expander(T["tut_globe_expander"]):
            st.markdown(T["tut_globe_md"])

        with st.expander(T["tut_cdf_expander"]):
            st.markdown(T["tut_cdf_md"])

        with st.expander(T["tut_quickstart_expander"]):
            st.markdown(T["tut_quickstart_md"])

        with st.expander(T["tut_glossary_expander"]):
            st.markdown(T["tut_glossary_md"])

    # ── Cost Analyzer tab ─────────────────────────────────────
    with tab_calculator:
        render_cost_analyzer(T)

    # ── Teacher Resources tab ──────────────────────────────────
    with tab_resources:
        st.markdown(T["res_heading"])
        st.info(T["res_intro"])

        st.markdown(T["res_labs_heading"])
        st.caption(T["res_labs_intro"])
        st.markdown(T["res_labs_md"])

        st.markdown(T["res_papers_heading"])
        st.caption(T["res_papers_intro"])
        st.markdown(T["res_papers_md"])

        st.markdown(T["res_videos_heading"])
        st.caption(T["res_videos_intro"])
        st.markdown(T["res_videos_md"])

        st.markdown(T["res_pedagogy_heading"])
        st.markdown(T["res_pedagogy_md"])

# ============================================================
# Step 2 — Monte Carlo CDF
# ============================================================

st.markdown("---")
st.markdown(T["step2_heading"])

if run_button:
    if static_path is None or la_path is None or mc_path is None:
        st.error(T["step2_error"])
    else:
        with st.status(T["step2_status"], expanded=True) as status:
            st.write(T["step2_write1"])
            st.write(T["step2_write2"])
            stats = monte_carlo(
                constellation, src, dst,
                config=config,
                usage_map=usage_map,
                trials=trials,
                seed=42,
                hotspot_ratio=hotspot_ratio,
                hotspot_rho=hotspot_rho,
                cos_threshold=-0.5,
                base_failed=base_failed_for_routing,
            )
            status.update(label=T["step2_done"], state="complete", expanded=False)

        static_arr        = stats["static_actual_arr"]
        la_arr            = stats["la_actual_arr"]
        mc_arr            = stats["mc_actual_arr"]
        flood_latency_arr = stats["flood_arr"]
        flood_score_arr   = stats.get("flood_score_arr", None)
        flood_success_ratio = stats.get("flood_success_ratio", None)

        col1, col2, col3 = st.columns(3)
        col1.metric(T["metric_static_avg"], f"{np.mean(static_arr):.2f} ms")
        col2.metric(
            T["metric_mc_avg"],
            f"{np.mean(mc_arr):.2f} ms",
            delta=f"{np.mean(mc_arr) - np.mean(static_arr):.2f} ms",
            delta_color="inverse",
        )
        if flood_success_ratio is not None:
            col3.metric(T["metric_flood_success"], f"{100 * flood_success_ratio:.1f} %")
        else:
            valid_flood = np.isfinite(flood_latency_arr).sum()
            col3.metric(T["metric_flood_valid"], f"{100 * valid_flood / len(flood_latency_arr):.1f} %")

        df_cdf = pd.DataFrame({
            "latency": np.concatenate([static_arr, la_arr, mc_arr, flood_latency_arr]),
            "policy": (
                ["Static"]     * len(static_arr) +
                ["Load-aware"] * len(la_arr) +
                ["Multi"]      * len(mc_arr) +
                ["Flood"]      * len(flood_latency_arr)
            ),
        })
        fig_cdf = px.ecdf(
            df_cdf, x="latency", color="policy",
            labels={"latency": T["cdf_x_label"]},
            title=T["cdf_title"],
        )
        st.plotly_chart(fig_cdf, width="stretch")

        n_inf_flood = int(np.sum(~np.isfinite(flood_latency_arr)))
        if n_inf_flood > 0:
            st.caption(T["flood_inf_caption"].format(n=n_inf_flood, total=len(flood_latency_arr)))

        csv_buf = io.StringIO()
        df_cdf.to_csv(csv_buf, index=False)
        st.download_button(
            label=T["download_cdf"],
            data=csv_buf.getvalue().encode("utf-8"),
            file_name="leo_flood_cdf_latency.csv",
            mime="text/csv",
        )

        with st.expander(T["cost_expander"], expanded=False):
            if flood_score_arr is not None:
                mc_score = stats["mc_agg_cost"]
                mc_scores_vec = np.full_like(flood_score_arr, mc_score, dtype=float)
                df_score = pd.DataFrame({
                    "cost": np.concatenate([mc_scores_vec, flood_score_arr]),
                    "policy": (
                        ["MC score (single)"] * len(mc_scores_vec) +
                        ["Flood score"]       * len(flood_score_arr)
                    ),
                })
                fig_score = px.ecdf(
                    df_score, x="cost", color="policy",
                    labels={"cost": T["cost_x_label"]},
                    title=T["cost_title"],
                )
                st.plotly_chart(fig_score, width="stretch")

                score_buf = io.StringIO()
                df_score.to_csv(score_buf, index=False)
                st.download_button(
                    label=T["download_score"],
                    data=score_buf.getvalue().encode("utf-8"),
                    file_name="leo_flood_cdf_score.csv",
                    mime="text/csv",
                )
            else:
                st.info(T["no_flood_score"])

        st.markdown(T["interpretation_md"])
else:
    st.info(T["idle_info"])
