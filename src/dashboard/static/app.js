// Global variables
let fluxChart;
let forecastChart;
let ws;
const maxLivePoints = 300; // 5 minutes at 1 Hz

// Element bindings
const systemStatusDot = document.getElementById("system-status-dot");
const systemStatusText = document.getElementById("system-status-text");
const connStatusDot = document.getElementById("conn-status-dot");
const connStatusText = document.getElementById("conn-status-text");
const latencyVal = document.getElementById("latency-val");
const currentProbText = document.getElementById("current-prob-text");
const alertsList = document.getElementById("alerts-list");
const alertCountBadge = document.getElementById("alert-count-badge");
const catalogBody = document.getElementById("catalog-body");

// Initialize Lucide vector icons
function initIcons() {
    if (window.lucide) {
        window.lucide.createIcons();
    }
}

// Chart configurations
function initCharts() {
    const ctxFlux = document.getElementById("fluxChart").getContext("2d");
    
    // Gradient definitions
    const orangeGrad = ctxFlux.createLinearGradient(0, 0, 0, 300);
    orangeGrad.addColorStop(0, "rgba(251, 146, 60, 0.4)");
    orangeGrad.addColorStop(1, "rgba(251, 146, 60, 0.0)");
    
    const blueGrad = ctxFlux.createLinearGradient(0, 0, 0, 300);
    blueGrad.addColorStop(0, "rgba(56, 189, 248, 0.4)");
    blueGrad.addColorStop(1, "rgba(56, 189, 248, 0.0)");

    fluxChart = new Chart(ctxFlux, {
        type: "line",
        data: {
            labels: [],
            datasets: [
                {
                    label: "SoLEXS (SXR)",
                    data: [],
                    borderColor: "#fb923c",
                    backgroundColor: orangeGrad,
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.1,
                    yAxisID: "y-sxr"
                },
                {
                    label: "HEL1OS (HXR)",
                    data: [],
                    borderColor: "#38bdf8",
                    backgroundColor: blueGrad,
                    borderWidth: 1.5,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.1,
                    yAxisID: "y-hxr"
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            scales: {
                x: {
                    type: "category",
                    grid: { color: "rgba(255, 255, 255, 0.02)" },
                    ticks: { color: "#64748b", maxTicksLimit: 8 }
                },
                "y-sxr": {
                    type: "linear",
                    position: "left",
                    grid: { color: "rgba(255, 255, 255, 0.03)" },
                    ticks: { 
                        color: "#fb923c",
                        callback: function(value) {
                            return value.toExponential(1);
                        }
                    },
                    title: { display: true, text: "SXR Flux (W/m²)", color: "#fb923c", font: { weight: "bold" } }
                },
                "y-hxr": {
                    type: "linear",
                    position: "right",
                    grid: { display: false },
                    ticks: { color: "#38bdf8" },
                    title: { display: true, text: "HXR Rate (Counts/s)", color: "#38bdf8", font: { weight: "bold" } }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });

    const ctxForecast = document.getElementById("forecastChart").getContext("2d");
    const yellowGrad = ctxForecast.createLinearGradient(0, 0, 0, 200);
    yellowGrad.addColorStop(0, "rgba(251, 191, 36, 0.3)");
    yellowGrad.addColorStop(1, "rgba(251, 191, 36, 0.0)");

    forecastChart = new Chart(ctxForecast, {
        type: "line",
        data: {
            labels: [],
            datasets: [
                {
                    label: "Probability",
                    data: [],
                    borderColor: "#fbbf24",
                    backgroundColor: yellowGrad,
                    borderWidth: 2,
                    pointRadius: 0,
                    fill: true,
                    tension: 0.2
                }
            ]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            animation: false,
            scales: {
                x: {
                    grid: { color: "rgba(255, 255, 255, 0.02)" },
                    ticks: { color: "#64748b", maxTicksLimit: 8 }
                },
                y: {
                    min: 0.0,
                    max: 1.0,
                    grid: { color: "rgba(255, 255, 255, 0.03)" },
                    ticks: { 
                        color: "#fbbf24",
                        callback: function(value) {
                            return (value * 100).toFixed(0) + "%";
                        }
                    }
                }
            },
            plugins: {
                legend: { display: false }
            }
        }
    });
}

// Fetch and load initial telemetry data
async function loadHistoricalData() {
    try {
        const response = await fetch("/api/telemetry?hours=1&points=200");
        const data = await response.json();
        
        if (data.solexs && data.solexs.length > 0) {
            // Clear chart
            fluxChart.data.labels = [];
            fluxChart.data.datasets[0].data = [];
            fluxChart.data.datasets[1].data = [];

            data.solexs.forEach((point, idx) => {
                const timeStr = new Date(point.time * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
                fluxChart.data.labels.push(timeStr);
                fluxChart.data.datasets[0].data.push(point.val);
                
                if (data.hel1os && data.hel1os[idx]) {
                    fluxChart.data.datasets[1].data.push(data.hel1os[idx].val);
                } else {
                    fluxChart.data.datasets[1].data.push(0.0);
                }
            });
            fluxChart.update();
        }
    } catch (e) {
        console.error("Failed to load historical telemetry:", e);
    }
}

// Fetch and render registered flares
async function loadFlareCatalog() {
    try {
        const response = await fetch("/api/flares?limit=10");
        const data = await response.json();
        
        if (data.length > 0) {
            catalogBody.innerHTML = "";
            data.forEach(flare => {
                const dateStr = new Date(flare.peak_time).toLocaleString();
                const cls = flare.flare_class || "C1.0";
                const badgeClass = cls.startsWith("X") ? "class-X" : (cls.startsWith("M") ? "class-M" : (cls.startsWith("C") ? "class-C" : "class-B"));
                
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td>${dateStr}</td>
                    <td><span class="class-badge ${badgeClass}">${cls}</span></td>
                    <td class="font-value">${flare.peak_flux.toExponential(2)}</td>
                    <td>${(flare.confidence * 100).toFixed(0)}%</td>
                `;
                catalogBody.appendChild(tr);
            });
        }
    } catch (e) {
        console.error("Failed to load flare catalog:", e);
    }
}

// Fetch and render alerts history
async function loadAlerts() {
    try {
        const response = await fetch("/api/alerts");
        const data = await response.json();
        
        if (data.length > 0) {
            alertsList.innerHTML = "";
            // Reverse list to show newest on top
            data.reverse().forEach(alert => {
                addAlertToUI(alert);
            });
        }
    } catch (e) {
        console.error("Failed to load alerts:", e);
    }
}

// Core WebSocket Handler for real-time broadcasts
function connectWebSocket() {
    const protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host = window.location.host;
    ws = new WebSocket(`${protocol}//${host}/ws/live`);
    
    ws.onopen = () => {
        connStatusDot.className = "status-dot green-glow";
        connStatusText.innerText = "CONNECTED";
    };
    
    ws.onclose = () => {
        connStatusDot.className = "status-dot orange-glow";
        connStatusText.innerText = "DISCONNECTED";
        // Auto-reconnect after 3 seconds
        setTimeout(connectWebSocket, 3000);
    };
    
    ws.onmessage = (event) => {
        const payload = JSON.parse(event.data);
        const now = new Date();
        const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        
        if (payload.type === "telemetry") {
            const data = payload.data;
            
            // 1. Calculate and update latency display
            const sentTime = new Date(data.timestamp);
            const lat = (now - sentTime) / 1000.0;
            latencyVal.innerText = `${lat.toFixed(3)}s`;
            
            // 2. Update status widgets
            const sysStatus = data.system_status || "NOMINAL";
            systemStatusText.innerText = sysStatus;
            if (sysStatus === "NOMINAL") {
                systemStatusDot.className = "status-dot green-glow";
            } else if (sysStatus.includes("DEGRADED")) {
                systemStatusDot.className = "status-dot orange-glow";
            } else {
                systemStatusDot.className = "status-dot red-glow";
            }
            
            // 3. Update forecast text
            const prob = data.forecast_prob || 0.0;
            currentProbText.innerText = `${(prob * 100).toFixed(1)}%`;
            
            // 4. Push point onto lightcurve chart
            fluxChart.data.labels.push(timeStr);
            fluxChart.data.datasets[0].data.push(data.solexs_flux);
            fluxChart.data.datasets[1].data.push(data.hel1os_flux);
            
            // Shift lists if length exceeds max points
            if (fluxChart.data.labels.length > maxLivePoints) {
                fluxChart.data.labels.shift();
                fluxChart.data.datasets[0].data.shift();
                fluxChart.data.datasets[1].data.shift();
            }
            fluxChart.update();

            // 5. Push point onto forecast chart
            forecastChart.data.labels.push(timeStr);
            forecastChart.data.datasets[0].data.push(prob);
            if (forecastChart.data.labels.length > maxLivePoints) {
                forecastChart.data.labels.shift();
                forecastChart.data.datasets[0].data.shift();
            }
            forecastChart.update();
            
        } else if (payload.type === "alert") {
            const alert = payload.data;
            addAlertToUI(alert);
            
            // Re-fetch catalog when a new flare is completed
            if (alert.alert_type === "FLARE_COMPLETED") {
                loadFlareCatalog();
            }
        }
    };
}

function addAlertToUI(alert) {
    // Check and remove empty state message if present
    const emptyMsg = alertsList.querySelector(".empty-state");
    if (emptyMsg) {
        emptyMsg.remove();
    }
    
    // Read count badge
    let count = parseInt(alertCountBadge.innerText) || 0;
    count += 1;
    alertCountBadge.innerText = `${count} ACTIVE`;
    
    const div = document.createElement("div");
    const severity = alert.severity.toLowerCase();
    div.className = `alert-item severity-${severity}`;
    
    const timeStr = new Date(alert.alert_time).toLocaleTimeString();
    
    let desc = "";
    if (alert.alert_type === "FLARE_COMPLETED") {
        desc = `Completed ${alert.details.flare_class} flare. SXR peak flux: ${alert.details.peak_flux.toExponential(2)} W/m². Integration Latency: ${alert.latency_seconds.toFixed(2)}s.`;
    } else if (alert.alert_type === "FLARE_ACTIVE") {
        desc = `Active solar flare detected (GOES ${alert.details.class}). SXR current flux: ${alert.details.solexs_flux.toExponential(2)} W/m².`;
    } else if (alert.alert_type.includes("FORECAST")) {
        desc = `Imminent flare hazard warning! Probabilistic early warning model indicates ${(alert.details.probability * 100).toFixed(0)}% chance of flare class >= C in next 30 mins.`;
    } else {
        desc = JSON.stringify(alert.details);
    }
    
    div.innerHTML = `
        <div class="alert-header">
            <span class="alert-title">${alert.alert_type.replace("_", " ")}</span>
            <span class="alert-time">${timeStr}</span>
        </div>
        <p class="alert-desc">${desc}</p>
    `;
    
    // Add to top of list
    alertsList.insertBefore(div, alertsList.firstChild);
}

// Onload setup
window.addEventListener("DOMContentLoaded", () => {
    initCharts();
    initIcons();
    loadHistoricalData();
    loadFlareCatalog();
    loadAlerts();
    connectWebSocket();
});
