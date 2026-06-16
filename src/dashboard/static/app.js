// Global variables
let fluxChart;
let forecastChart;
let ws;
const maxLivePoints = 300; // 5 minutes at 1 Hz

// State variables
let isReplayActive = false;
let isModelTrained = false;
let xgboostAvailable = false;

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

// New dynamic elements
const goesClassVal = document.getElementById("goes-class-val");
const driftStatusDot = document.getElementById("drift-status-dot");
const driftStatusText = document.getElementById("drift-status-text");
const replayBtn = document.getElementById("replay-btn");
const replayBanner = document.getElementById("replay-banner");
const trainingBanner = document.getElementById("training-banner");
const solexsMultSlider = document.getElementById("solexs-mult-slider");
const solexsMultVal = document.getElementById("solexs-mult-val");
const hel1osMultSlider = document.getElementById("hel1os-mult-slider");
const hel1osMultVal = document.getElementById("hel1os-mult-val");
const whatifProbText = document.getElementById("whatif-prob-text");
const leadTimeVal = document.getElementById("lead-time-val");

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
                },
                {
                    label: "HXR Neupert Precursor",
                    data: [],
                    borderColor: "#38bdf8",
                    borderWidth: 1.5,
                    borderDash: [5, 4],
                    pointRadius: 0,
                    fill: false,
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
                const badgeClass = cls.startsWith("X") ? "goes-badge class-X" : (cls.startsWith("M") ? "goes-badge class-M" : (cls.startsWith("C") ? "goes-badge class-C" : (cls.startsWith("B") ? "goes-badge class-B" : "goes-badge class-A")));
                
                const tr = document.createElement("tr");
                tr.innerHTML = `
                    <td>${dateStr}</td>
                    <td><span class="${badgeClass}">${cls}</span></td>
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

// Fetch and monitor forecasting model status
async function checkModelStatus() {
    try {
        const response = await fetch("/api/model/status");
        const status = await response.json();
        isModelTrained = status.trained;
        xgboostAvailable = status.xgboost_available;
        
        if (!isModelTrained) {
            trainingBanner.style.display = "flex";
            currentProbText.innerText = "TRAINING...";
        } else {
            trainingBanner.style.display = "none";
        }
    } catch (e) {
        console.error("Failed to retrieve model status:", e);
    }
}

function startModelStatusPolling() {
    checkModelStatus();
    const interval = setInterval(async () => {
        await checkModelStatus();
        if (isModelTrained) {
            clearInterval(interval);
            updateWhatIfForecast(); // run initial what-if now that model is ready
        }
    }, 3000);
}

// Debounced What-if implementation
let whatifTimeout;
function debouncedWhatIf() {
    const sxr = parseFloat(solexsMultSlider.value) || 1.0;
    const hxr = parseFloat(hel1osMultSlider.value) || 1.0;
    solexsMultVal.innerText = `${sxr.toFixed(1)}`;
    hel1osMultVal.innerText = `${hxr.toFixed(1)}`;
    clearTimeout(whatifTimeout);
    whatifTimeout = setTimeout(updateWhatIfForecast, 150);
}

async function updateWhatIfForecast() {
    const sxrMult = parseFloat(solexsMultSlider.value) || 1.0;
    const hxrMult = parseFloat(hel1osMultSlider.value) || 1.0;
    
    try {
        const response = await fetch(`/api/forecast/whatif?solexs_mult=${sxrMult}&hel1os_mult=${hxrMult}`);
        const result = await response.json();
        
        if (result.error) {
            whatifProbText.innerText = "N/A";
            return;
        }
        
        let prob = result.whatif_prob || 0.0;
        // Cap forecast probability at 95%
        if (prob > 0.95) {
            prob = 0.95;
        }
        
        if (!isModelTrained) {
            whatifProbText.innerText = "TRAINING...";
        } else if (!xgboostAvailable) {
            whatifProbText.innerText = "UNCALIBRATED";
        } else {
            whatifProbText.innerText = `${(prob * 100).toFixed(1)}%`;
        }
    } catch (e) {
        console.error("Failed to run what-if causal inference:", e);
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
        setTimeout(connectWebSocket, 3000);
    };
    
    ws.onmessage = (event) => {
        const payload = JSON.parse(event.data);
        const now = new Date();
        const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        
        if (payload.type === "telemetry") {
            const data = payload.data;
            
            // Ignore live telemetry during active historical replay
            if (isReplayActive && !data.is_replay) {
                return;
            }
            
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
            
            // 3. Update GOES class widget in header
            if (goesClassVal && data.goes_class) {
                goesClassVal.innerText = data.goes_class;
                const letter = data.goes_class.charAt(0);
                goesClassVal.className = `goes-badge class-${letter}`;
            }
            
            // 4. Update Data Drift widget in header
            if (driftStatusText && driftStatusDot) {
                if (data.drift_detected) {
                    driftStatusText.innerText = "DRIFT DETECTED";
                    driftStatusText.style.color = "var(--color-warning)";
                    driftStatusDot.className = "status-dot orange-glow";
                } else {
                    driftStatusText.innerText = "STABLE";
                    driftStatusText.style.color = "var(--color-success)";
                    driftStatusDot.className = "status-dot green-glow";
                }
            }
            
            // 5. Update forecast text with cap and calibration checks
            let prob = data.forecast_prob || 0.0;
            if (prob > 0.95) {
                prob = 0.95;
            }
            
            if (!isModelTrained) {
                currentProbText.innerText = "TRAINING...";
            } else if (!xgboostAvailable) {
                currentProbText.innerText = "UNCALIBRATED";
            } else {
                currentProbText.innerText = `${(prob * 100).toFixed(1)}%`;
            }
            
            // 6. Push point onto lightcurve chart
            fluxChart.data.labels.push(timeStr);
            fluxChart.data.datasets[0].data.push(data.solexs_flux);
            fluxChart.data.datasets[1].data.push(data.hel1os_flux);
            
            if (fluxChart.data.labels.length > maxLivePoints) {
                fluxChart.data.labels.shift();
                fluxChart.data.datasets[0].data.shift();
                fluxChart.data.datasets[1].data.shift();
            }
            fluxChart.update();

            // 7. Push point onto forecast chart (+ HXR Neupert precursor overlay)
            forecastChart.data.labels.push(timeStr);
            forecastChart.data.datasets[0].data.push(prob);
            forecastChart.data.datasets[1].data.push(data.neupert ?? null);
            if (forecastChart.data.labels.length > maxLivePoints) {
                forecastChart.data.labels.shift();
                forecastChart.data.datasets[0].data.shift();
                forecastChart.data.datasets[1].data.shift();
            }
            forecastChart.update();
            
        } else if (payload.type === "alert") {
            const alert = payload.data;
            addAlertToUI(alert);
            
            if (alert.alert_type === "FLARE_COMPLETED") {
                loadFlareCatalog();
            }
        } else if (payload.type === "replay_status") {
            const active = payload.data.active;
            isReplayActive = active;
            if (active) {
                replayBanner.style.display = "flex";
                replayBtn.disabled = true;
                replayBtn.innerText = "REPLAY IN PROGRESS";
                // Clear charts for fresh replay plotting
                fluxChart.data.labels = [];
                fluxChart.data.datasets[0].data = [];
                fluxChart.data.datasets[1].data = [];
                forecastChart.data.labels = [];
                forecastChart.data.datasets[0].data = [];
                forecastChart.data.datasets[1].data = [];
                fluxChart.update();
                forecastChart.update();
                if (leadTimeVal) {
                    leadTimeVal.innerText = "MEASURING...";
                    leadTimeVal.style.color = "var(--text-secondary)";
                }
            } else {
                replayBanner.style.display = "none";
                replayBtn.disabled = false;
                replayBtn.innerHTML = `<i data-lucide="play" class="btn-icon"></i> REPLAY HISTORICAL FLARE`;
                initIcons();
                loadHistoricalData();
            }
        } else if (payload.type === "replay_summary") {
            const s = payload.data;
            if (leadTimeVal) {
                const mins = (s.lead_time_seconds || 0) / 60.0;
                leadTimeVal.innerText = `${mins.toFixed(1)} min`;
                leadTimeVal.style.color = mins > 0 ? "var(--color-success)" : "var(--text-secondary)";
                leadTimeVal.title = `HXR precursor warning issued ${mins.toFixed(1)} min before the ${s.peak_class} SXR peak`;
            }
        }
    };
}

function addAlertToUI(alert) {
    const emptyMsg = alertsList.querySelector(".empty-state");
    if (emptyMsg) {
        emptyMsg.remove();
    }
    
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
    } else if (alert.alert_type === "DISTRIBUTION_DRIFT") {
        desc = `Feature telemetry distribution drift flagged! KS test p-value: ${alert.details.p_value.toExponential(4)}. Calibration coefficients re-verifying.`;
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
    
    alertsList.insertBefore(div, alertsList.firstChild);
}

let speedDebounceTimeout;
function handleHeaderSpeedChange() {
    const label = document.getElementById("speed-slider-label");
    const slider = document.getElementById("header-speed-slider");
    if (!label || !slider) return;
    const val = parseFloat(slider.value) || 1.0;
    const valStr = val.toFixed(1);
    label.innerText = `Speed: ${valStr}`;
    
    clearTimeout(speedDebounceTimeout);
    speedDebounceTimeout = setTimeout(async () => {
        try {
            await fetch("/api/pipeline/speed", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ speed_multiplier: val })
            });
        } catch (e) {
            console.error("Failed to update pipeline speed:", e);
        }
    }, 500);
}

async function handleScanFiles() {
    const solexsDir = document.getElementById("solexs-dir").value;
    const hel1osDir = document.getElementById("hel1os-dir").value;
    const scanResult = document.getElementById("scan-result");
    if (!scanResult) return;
    
    scanResult.innerText = "Scanning directories...";
    scanResult.style.color = "var(--text-secondary)";
    
    try {
        const currentConfigResp = await fetch("/api/pipeline/config");
        const currentConfig = await currentConfigResp.json();
        
        await fetch("/api/pipeline/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                mode: "real",
                solexs_dir: solexsDir,
                hel1os_dir: hel1osDir,
                start_time: currentConfig.start_time || "",
                end_time: currentConfig.end_time || "",
                speed_multiplier: currentConfig.speed_multiplier || 1.0
            })
        });
        
        const filesResp = await fetch("/api/pipeline/files");
        const files = await filesResp.json();
        
        if (files.detail) {
            scanResult.innerText = `Error: ${files.detail}`;
            scanResult.style.color = "var(--color-danger)";
        } else {
            let range = "no files";
            if (files.solexs_count > 0 && files.hel1os_count > 0) {
                range = `${files.solexs_first} to ${files.hel1os_last}`;
            } else if (files.solexs_count > 0) {
                range = `${files.solexs_first} to ${files.solexs_last}`;
            } else if (files.hel1os_count > 0) {
                range = `${files.hel1os_first} to ${files.hel1os_last}`;
            }
            scanResult.innerText = `Found ${files.solexs_count} SoLEXS files, ${files.hel1os_count} HEL1OS files covering [${range}]`;
            scanResult.style.color = "var(--color-success)";
        }
    } catch (e) {
        scanResult.innerText = `Scan failed: ${e.message}`;
        scanResult.style.color = "var(--color-danger)";
    }
}

async function handleStartAnalysis() {
    const mode = document.querySelector('input[name="source-mode"]:checked').value;
    const solexsDir = document.getElementById("solexs-dir").value;
    const hel1osDir = document.getElementById("hel1os-dir").value;
    const speed = parseFloat(document.getElementById("preflight-speed-slider").value) || 1.0;
    
    const rawStart = document.getElementById("start-time-input").value; // "2026-06-12T00:00"
    const rawEnd = document.getElementById("end-time-input").value;
    
    // Treat datetime-local values as UTC by appending :00Z, NOT passing through new Date()
    // which would apply the browser's local timezone offset and corrupt the stored UTC times.
    const startTime = rawStart ? (rawStart.endsWith('Z') ? rawStart : rawStart + ':00Z') : null;
    const endTime = rawEnd ? (rawEnd.endsWith('Z') ? rawEnd : rawEnd + ':00Z') : null;
    
    try {
        const resp = await fetch("/api/pipeline/config", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                mode: mode,
                solexs_dir: solexsDir,
                hel1os_dir: hel1osDir,
                start_time: startTime,
                end_time: endTime,
                speed_multiplier: speed
            })
        });
        
        const result = await resp.json();
        if (result.detail) {
            alert(`Configuration failed: ${result.detail}`);
            return;
        }
        
        const headerSlider = document.getElementById("header-speed-slider");
        if (headerSlider) {
            headerSlider.value = speed;
            document.getElementById("speed-slider-label").innerText = `Speed: ${speed.toFixed(1)}x`;
        }
        
        closePreflightAndStart();
    } catch (e) {
        alert(`Failed to start analysis: ${e.message}`);
    }
}

function closePreflightAndStart() {
    document.getElementById("preflight-overlay").style.display = "none";
    loadHistoricalData();
    loadFlareCatalog();
    loadAlerts();
    startModelStatusPolling();
    connectWebSocket();
}

// Onload setup
window.addEventListener("DOMContentLoaded", async () => {
    initCharts();
    initIcons();
    
    // Pre-populate pre-flight configuration from database/file config settings
    try {
        const configResp = await fetch("/api/pipeline/config");
        const currentConfig = await configResp.json();
        
        if (currentConfig) {
            if (currentConfig.mode === "real") {
                document.querySelector('input[name="source-mode"][value="real"]').checked = true;
                document.getElementById("real-fields").style.display = "block";
            } else {
                document.querySelector('input[name="source-mode"][value="simulator"]').checked = true;
                document.getElementById("real-fields").style.display = "none";
            }
            
            document.getElementById("solexs-dir").value = currentConfig.solexs_dir || "";
            document.getElementById("hel1os-dir").value = currentConfig.hel1os_dir || "";
            
            if (currentConfig.start_time) {
                // Convert UTC ISO to local YYYY-MM-DDTHH:MM format
                const localStart = new Date(currentConfig.start_time).toISOString().slice(0, 16);
                document.getElementById("start-time-input").value = localStart;
            }
            if (currentConfig.end_time) {
                const localEnd = new Date(currentConfig.end_time).toISOString().slice(0, 16);
                document.getElementById("end-time-input").value = localEnd;
            }
            
            const speed = currentConfig.speed_multiplier || 1.0;
            document.getElementById("preflight-speed-slider").value = speed;
            document.getElementById("preflight-speed-label").innerText = `Playback Speed (x): ${speed.toFixed(1)}`;
            
            const headerSlider = document.getElementById("header-speed-slider");
            if (headerSlider) {
                headerSlider.value = speed;
                document.getElementById("speed-slider-label").innerText = `Speed: ${speed.toFixed(1)}`;
            }
        }
    } catch (e) {
        console.error("Failed to load initial pipeline configuration:", e);
    }
    
    // Preflight Overlay Event Wiring
    const modeRadios = document.querySelectorAll('input[name="source-mode"]');
    const realFields = document.getElementById("real-fields");
    modeRadios.forEach(radio => {
        radio.addEventListener("change", () => {
            if (radio.value === "real") {
                realFields.style.display = "block";
            } else {
                realFields.style.display = "none";
            }
        });
    });
    
    const preflightSlider = document.getElementById("preflight-speed-slider");
    const preflightLabel = document.getElementById("preflight-speed-label");
    if (preflightSlider && preflightLabel) {
        preflightSlider.addEventListener("input", () => {
            preflightLabel.innerText = `Playback Speed (x): ${(parseFloat(preflightSlider.value) || 1.0).toFixed(1)}`;
        });
    }
    
    const headerSpeedSlider = document.getElementById("header-speed-slider");
    if (headerSpeedSlider) {
        headerSpeedSlider.addEventListener("input", handleHeaderSpeedChange);
    }
    
    const scanBtn = document.getElementById("scan-btn");
    if (scanBtn) {
        scanBtn.addEventListener("click", handleScanFiles);
    }
    
    const startAnalysisBtn = document.getElementById("start-analysis-btn");
    if (startAnalysisBtn) {
        startAnalysisBtn.addEventListener("click", handleStartAnalysis);
    }
    
    const skipConfigBtn = document.getElementById("skip-config-btn");
    if (skipConfigBtn) {
        skipConfigBtn.addEventListener("click", closePreflightAndStart);
    }
    
    // Sliders setup
    if (solexsMultSlider) {
        solexsMultSlider.addEventListener("input", debouncedWhatIf);
    }
    if (hel1osMultSlider) {
        hel1osMultSlider.addEventListener("input", debouncedWhatIf);
    }
    
    // Replay button setup
    if (replayBtn) {
        replayBtn.addEventListener("click", async () => {
            try {
                replayBtn.disabled = true;
                replayBtn.innerText = "REPLAYING...";
                const response = await fetch("/api/replay/start", { method: "POST" });
                const result = await response.json();
                if (result.status === "ERROR") {
                    alert(result.message);
                    replayBtn.disabled = false;
                    replayBtn.innerHTML = `<i data-lucide="play" class="btn-icon"></i> REPLAY HISTORICAL FLARE`;
                    initIcons();
                }
            } catch (e) {
                console.error("Failed to start replay:", e);
                replayBtn.disabled = false;
                replayBtn.innerHTML = `<i data-lucide="play" class="btn-icon"></i> REPLAY HISTORICAL FLARE`;
                initIcons();
            }
        });
    }
});
