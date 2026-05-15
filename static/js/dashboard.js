document.addEventListener('DOMContentLoaded', () => {
    const themeToggle = document.getElementById('theme-toggle');
    const htmlEl = document.documentElement;

    // Theme toggle logic
    let isDark = false;
    if (themeToggle) {
        themeToggle.addEventListener('click', () => {
            isDark = !isDark;
            if (isDark) {
                htmlEl.setAttribute('data-theme', 'dark');
                themeToggle.textContent = '☀️';
            } else {
                htmlEl.setAttribute('data-theme', 'light');
                themeToggle.textContent = '🌙';
            }
            if (window.energyChart) {
                updateChartColors();
            }
        });
    }

    function updateChartColors() {
        const textColor = getComputedStyle(document.documentElement).getPropertyValue('--text-muted').trim();
        const gridColor = getComputedStyle(document.documentElement).getPropertyValue('--border-color').trim();
        
        window.energyChart.options.scales.x.ticks.color = textColor;
        window.energyChart.options.scales.y.ticks.color = textColor;
        window.energyChart.options.scales.x.grid.color = gridColor;
        window.energyChart.options.scales.y.grid.color = gridColor;
        window.energyChart.options.plugins.legend.labels.color = textColor;
        window.energyChart.update();
    }

    let chartInstance = null;
    let realtimeInterval = null;

    // Fetch and render data
    async function loadData() {
        try {
            const response = await fetch('/api/dashboard-data');
            const data = await response.json();

            if (data.error) {
                console.error(data.error);
                return;
            }

            // Update stats
            document.getElementById('stat-elec').textContent = data.stats.electricity.toFixed(2) + ' W';
            document.getElementById('stat-gas').textContent = data.stats.gas.toFixed(3) + ' G';
            document.getElementById('stat-water').textContent = data.stats.water.toFixed(2) + ' V';
            document.getElementById('stat-cost').textContent = '$' + data.stats.cost.toFixed(4);

            // Update analytics
            updateAnalytics(data);

            // Create chart
            const ctx = document.getElementById('energyChart').getContext('2d');
            
            // Render smooth curves like in the screenshot
            const allLabels = [...data.history.labels];
            
            // Both datasets are the same length (just the scrolling history window)
            const paddedActual = [...data.history.actual];
            const fullPredicted = [...data.history.predicted];

            const textColor = getComputedStyle(document.documentElement).getPropertyValue('--text-muted').trim();
            const gridColor = getComputedStyle(document.documentElement).getPropertyValue('--border-color').trim();
            const accentColor = '#4C6EF5'; // Blue color from screenshot

            // Gradient for the area under 'Actual' curve
            let gradient = ctx.createLinearGradient(0, 0, 0, 400);
            gradient.addColorStop(0, 'rgba(76, 110, 245, 0.2)');
            gradient.addColorStop(1, 'rgba(76, 110, 245, 0.0)');

            if (chartInstance) {
                chartInstance.destroy();
            }

            chartInstance = new Chart(ctx, {
                type: 'line',
                data: {
                    labels: allLabels,
                    datasets: [
                        {
                            label: 'Actual',
                            data: paddedActual,
                            borderColor: accentColor,
                            backgroundColor: gradient,
                            borderWidth: 2,
                            fill: true,
                            pointRadius: 0,
                            pointHoverRadius: 5,
                            tension: 0.4 // Smooth curve
                        },
                        {
                            label: 'Predicted',
                            data: fullPredicted,
                            borderColor: '#F56565', // Red-ish color to distinguish prediction
                            backgroundColor: 'transparent',
                            borderWidth: 2,
                            borderDash: [5, 5], // Dashed line
                            fill: false,
                            pointRadius: 0,
                            pointHoverRadius: 5,
                            tension: 0.4 // Smooth curve
                        }
                    ]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    animation: false,
                    interaction: {
                        mode: 'index',
                        intersect: false,
                    },
                    plugins: {
                        legend: {
                            position: 'top',
                            align: 'end',
                            labels: {
                                color: textColor,
                                usePointStyle: true,
                                boxWidth: 6,
                                font: {
                                    family: "'Inter', sans-serif",
                                    size: 12
                                }
                            }
                        },
                        tooltip: {
                            backgroundColor: 'rgba(255, 255, 255, 0.9)',
                            titleColor: '#000',
                            bodyColor: '#000',
                            borderColor: '#eee',
                            borderWidth: 1,
                            titleFont: { family: "'Inter', sans-serif" },
                            bodyFont: { family: "'Inter', sans-serif" },
                            padding: 12,
                            cornerRadius: 8,
                            boxPadding: 4
                        }
                    },
                    scales: {
                        x: {
                            grid: {
                                display: false, // Hidden vertical grid lines like screenshot
                                drawBorder: false
                            },
                            ticks: {
                                color: textColor,
                                maxTicksLimit: 12,
                                font: { size: 10 }
                            }
                        },
                        y: {
                            grid: {
                                color: gridColor,
                                drawBorder: false,
                                borderDash: [5, 5]
                            },
                            ticks: {
                                color: textColor,
                                font: { size: 10 },
                                padding: 10
                            },
                            beginAtZero: false // Scaled to fit data nicely
                        }
                    }
                }
            });
            window.energyChart = chartInstance;

            // Start realtime fluctuation
            startRealtimeSimulation(data.history.actual);

        } catch (err) {
            console.error('Failed to load dashboard data:', err);
        }
    }

    function startRealtimeSimulation(baseHistory) {
        if (realtimeInterval) clearInterval(realtimeInterval);
        let tick = 0;
        let lastVal = baseHistory[baseHistory.length - 1] || 1000;

        realtimeInterval = setInterval(() => {
            if (!chartInstance) return;

            tick++;
            
            // Get current chart data
            const labels = chartInstance.data.labels;
            const actualData = chartInstance.data.datasets[0].data;
            const predictedData = chartInstance.data.datasets[1].data;

            // Generate next timestamp string
            const now = new Date();
            const nextLabel = now.toLocaleTimeString('en-US', { hour: '2-digit', minute: '2-digit', second: '2-digit' });

            // Generate new fluctuating actual value
            const noise = (Math.random() - 0.5) * 80; // +/- 40
            const nextActual = lastVal + Math.sin(tick / 5) * 100 + noise;
            lastVal = nextActual;

            // Generate new predicted value
            const nextPredicted = nextActual + (Math.random() - 0.5) * 60;

            // Shift arrays to create scrolling effect
            labels.shift();
            labels.push(nextLabel);

            // Shift Actual array
            actualData.shift();
            actualData.push(nextActual);

            // Shift Predicted array
            predictedData.shift();
            predictedData.push(nextPredicted);

            chartInstance.update();

            // Also slightly fluctuate the stats in the UI
            document.getElementById('stat-elec').textContent = nextActual.toFixed(2) + ' W';
            document.getElementById('stat-cost').textContent = '$' + ((nextActual / 1000) * 0.15).toFixed(4);
            
        }, 1000); // Update every 1 second
    }
    
    // SPA Navigation
    const navItems = document.querySelectorAll('.nav-item');
    const views = document.querySelectorAll('.view-section');

    navItems.forEach(item => {
        item.addEventListener('click', () => {
            // Update active nav state
            navItems.forEach(nav => nav.classList.remove('active'));
            item.classList.add('active');

            // Show target view
            const targetId = item.getAttribute('data-target');
            views.forEach(view => {
                if(view.id === targetId) {
                    view.style.display = 'block';
                } else {
                    view.style.display = 'none';
                }
            });
        });
    });

    // Upload logic
    const fileInput = document.getElementById('file-input');
    const btnSelectFile = document.getElementById('btn-select-file');

    if (btnSelectFile && fileInput) {
        btnSelectFile.addEventListener('click', () => fileInput.click());

        fileInput.addEventListener('change', async (e) => {
            const file = e.target.files[0];
            if (!file) return;

            const formData = new FormData();
            formData.append('file', file);

            btnSelectFile.textContent = 'Uploading...';
            btnSelectFile.disabled = true;

            try {
                const res = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                const data = await res.json();
                if (data.error) {
                    alert('Error: ' + data.error);
                } else {
                    alert('Data uploaded successfully!');
                    // Reload data
                    await loadData();
                    // Switch to analytics view
                    navItems[1].click(); 
                }
            } catch(err) {
                console.error('Upload failed:', err);
                alert('Upload failed.');
            } finally {
                btnSelectFile.textContent = 'Select File';
                btnSelectFile.disabled = false;
                fileInput.value = ''; // reset
            }
        });
    }

    // Populate Analytics
    function updateAnalytics(data) {
        if(data.performance) {
            document.getElementById('metric-mae').textContent = data.performance.mae;
            document.getElementById('metric-rmse').textContent = data.performance.rmse;
            document.getElementById('metric-r2').textContent = data.performance.r2;
        }
        
        const container = document.getElementById('insights-container');
        if (data.insights && data.insights.length > 0) {
            container.innerHTML = '';
            data.insights.forEach(insight => {
                const div = document.createElement('div');
                div.className = 'insight-item';
                div.style.marginBottom = '0.5rem';
                div.textContent = insight;
                container.appendChild(div);
            });
        }
        
        // Show/hide Skip Playback based on demo mode
        const skipBtn = document.getElementById('btn-skip-playback');
        if (skipBtn) {
            if (data.is_demo) skipBtn.style.display = 'flex';
            else skipBtn.style.display = 'none';
        }
    }

    loadData();
});
