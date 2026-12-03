/**
 * script.js - Plant Leaf Disease Detection & Severity Estimation System
 * Handles Drag & Drop Uploads, Webcam Stream, Real-Time Continuous Frame Analysis,
 * and Dynamic Diagnostic UI Rendering.
 */

document.addEventListener('DOMContentLoaded', function () {
    // ==========================================
    // DOM ELEMENTS
    // ==========================================
    // Upload Elements
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const uploadForm = document.getElementById('uploadForm');
    const uploadPreviewContainer = document.getElementById('uploadPreviewContainer');
    const uploadPreviewImg = document.getElementById('uploadPreviewImg');
    const uploadFileInfo = document.getElementById('uploadFileInfo');
    const removeImageBtn = document.getElementById('removeImageBtn');
    const btnAnalyzeUpload = document.getElementById('btnAnalyzeUpload');

    // Webcam Elements
    const webcamVideo = document.getElementById('webcamVideo');
    const webcamCanvas = document.getElementById('webcamCanvas');
    const webcamStatusBadge = document.getElementById('webcamStatusBadge');
    const webcamStatusText = document.getElementById('webcamStatusText');
    const btnStartCamera = document.getElementById('btnStartCamera');
    const btnCaptureFrame = document.getElementById('btnCaptureFrame');
    const btnStopCamera = document.getElementById('btnStopCamera');
    const realtimeToggle = document.getElementById('realtimeToggle');
    const intervalSlider = document.getElementById('intervalSlider');
    const streamMetrics = document.getElementById('streamMetrics');
    const fpsCounter = document.getElementById('fpsCounter');
    const latencyCounter = document.getElementById('latencyCounter');

    // Severity Threshold Elements
    const thresholdMild = document.getElementById('thresholdMild');
    const thresholdMod = document.getElementById('thresholdMod');

    // Results Card Elements
    const resultsPlaceholder = document.getElementById('resultsPlaceholder');
    const resultsContent = document.getElementById('resultsContent');
    const processingTimeBadge = document.getElementById('processingTimeBadge');
    const resCropBadge = document.getElementById('resCropBadge');
    const resDiseaseName = document.getElementById('resDiseaseName');
    const resPathogen = document.getElementById('resPathogen');
    const resSeverityBadge = document.getElementById('resSeverityBadge');
    const resConfidence = document.getElementById('resConfidence');
    const resSeverityPct = document.getElementById('resSeverityPct');
    const severityMeterBar = document.getElementById('severityMeterBar');
    const resTotalPixels = document.getElementById('resTotalPixels');
    const resInfectedPixels = document.getElementById('resInfectedPixels');
    const resOrigImg = document.getElementById('resOrigImg');
    const resLocImg = document.getElementById('resLocImg');
    const btnFullReport = document.getElementById('btnFullReport');
    const btnBrowseTreatments = document.getElementById('btnBrowseTreatments');
    const resSeverityActionBadge = document.getElementById('resSeverityActionBadge');
    const resSeverityAction = document.getElementById('resSeverityAction');
    const resSymptoms = document.getElementById('resSymptoms');
    const resCauses = document.getElementById('resCauses');
    const resManagementList = document.getElementById('resManagementList');
    const resPreventiveList = document.getElementById('resPreventiveList');
    const resTreatmentShort = document.getElementById('resTreatmentShort');
    const resDisclaimer = document.getElementById('resDisclaimer');
    const stagesContainer = document.getElementById('stagesContainer');

    // Global State
    let webcamStream = null;
    let realtimeTimer = null;
    let isProcessingFrame = false;
    let frameCount = 0;
    let lastFpsCalcTime = performance.now();

    // ==========================================
    // MODULE 1 - OPTION A: FILE UPLOAD HANDLERS
    // ==========================================
    if (dropzone && fileInput) {
        // Drag and drop events
        ['dragenter', 'dragover'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.add('dragover');
            }, false);
        });

        ['dragleave', 'drop'].forEach(eventName => {
            dropzone.addEventListener(eventName, (e) => {
                e.preventDefault();
                e.stopPropagation();
                dropzone.classList.remove('dragover');
            }, false);
        });

        dropzone.addEventListener('drop', (e) => {
            const dt = e.dataTransfer;
            const files = dt.files;
            if (files.length > 0) {
                handleFileSelection(files[0]);
            }
        });

        fileInput.addEventListener('change', function () {
            if (this.files && this.files[0]) {
                handleFileSelection(this.files[0]);
            }
        });

        function handleFileSelection(file) {
            const validTypes = ['image/jpeg', 'image/png', 'image/jpg'];
            if (!validTypes.includes(file.type)) {
                alert('Invalid file format. Please upload a JPG, JPEG, or PNG leaf image.');
                return;
            }

            if (file.size > 16 * 1024 * 1024) {
                alert('File size exceeds the 16MB limit.');
                return;
            }

            const reader = new FileReader();
            reader.onload = function (e) {
                uploadPreviewImg.src = e.target.result;
                uploadPreviewContainer.classList.remove('d-none');
                dropzone.classList.add('d-none');
                btnAnalyzeUpload.disabled = false;
                const sizeKB = (file.size / 1024).toFixed(1);
                uploadFileInfo.innerHTML = `<strong>${file.name}</strong> (${sizeKB} KB)`;
            };
            reader.readAsDataURL(file);
        }

        if (removeImageBtn) {
            removeImageBtn.addEventListener('click', function () {
                fileInput.value = '';
                uploadPreviewImg.src = '#';
                uploadPreviewContainer.classList.add('d-none');
                dropzone.classList.remove('d-none');
                btnAnalyzeUpload.disabled = true;
            });
        }

        if (uploadForm) {
            uploadForm.addEventListener('submit', function (e) {
                e.preventDefault();
                if (!fileInput.files || !fileInput.files[0]) {
                    alert('Please select a leaf image first.');
                    return;
                }

                const formData = new FormData();
                formData.append('image', fileInput.files[0]);
                if (thresholdMild) formData.append('threshold_mild', thresholdMild.value);
                if (thresholdMod) formData.append('threshold_moderate', thresholdMod.value);

                setLoadingState(true, 'Analyzing specimen...');

                fetch('/predict', {
                    method: 'POST',
                    body: formData
                })
                    .then(response => {
                        if (!response.ok) throw new Error('Network response was not ok');
                        return response.json();
                    })
                    .then(data => {
                        setLoadingState(false);
                        if (data.success) {
                            renderAnalysisResults(data);
                        } else {
                            alert('Diagnosis Error: ' + (data.error || 'Failed to analyze leaf'));
                        }
                    })
                    .catch(error => {
                        setLoadingState(false);
                        console.error('Upload Error:', error);
                        alert('Error communicating with backend: ' + error.message);
                    });
            });
        }
    }

    // ==========================================
    // MODULE 1 - OPTION B: WEBCAM CAPTURE HANDLERS
    // ==========================================
    if (btnStartCamera) {
        btnStartCamera.addEventListener('click', async function () {
            try {
                const constraints = {
                    video: {
                        width: { ideal: 640 },
                        height: { ideal: 480 },
                        facingMode: 'environment'
                    }
                };

                webcamStream = await navigator.mediaDevices.getUserMedia(constraints);
                webcamVideo.srcObject = webcamStream;
                await webcamVideo.play();

                // Update UI state
                webcamStatusBadge.style.display = 'flex';
                webcamStatusText.innerText = 'Live Feed Active';
                btnStartCamera.disabled = true;
                btnCaptureFrame.disabled = false;
                btnStopCamera.disabled = false;
                realtimeToggle.disabled = false;
            } catch (err) {
                console.error('Camera access error:', err);
                alert('Could not access webcam: ' + err.message + '\nPlease check camera permissions in your browser.');
            }
        });

        btnStopCamera.addEventListener('click', stopWebcam);

        function stopWebcam() {
            if (realtimeTimer) {
                clearInterval(realtimeTimer);
                realtimeTimer = null;
                realtimeToggle.checked = false;
            }

            if (webcamStream) {
                webcamStream.getTracks().forEach(track => track.stop());
                webcamStream = null;
            }

            webcamVideo.srcObject = null;
            webcamStatusText.innerText = 'Camera Inactive';
            btnStartCamera.disabled = false;
            btnCaptureFrame.disabled = true;
            btnStopCamera.disabled = true;
            realtimeToggle.disabled = true;
            streamMetrics.style.display = 'none';
        }

        btnCaptureFrame.addEventListener('click', function () {
            if (!webcamStream) return;
            const b64Data = captureCurrentFrame();
            if (!b64Data) return;

            setLoadingState(true, 'Analyzing webcam frame...');
            sendFrameForAnalysis(b64Data, false);
        });

        // Continuous Real-Time Stream Toggle
        if (realtimeToggle) {
            realtimeToggle.addEventListener('change', function () {
                if (this.checked) {
                    const interval = parseInt(intervalSlider ? intervalSlider.value : 1000, 10);
                    streamMetrics.style.display = 'block';
                    lastFpsCalcTime = performance.now();
                    frameCount = 0;

                    realtimeTimer = setInterval(() => {
                        if (!isProcessingFrame && webcamStream) {
                            const b64Data = captureCurrentFrame();
                            if (b64Data) {
                                sendFrameForAnalysis(b64Data, true);
                            }
                        }
                    }, interval);
                } else {
                    if (realtimeTimer) {
                        clearInterval(realtimeTimer);
                        realtimeTimer = null;
                    }
                    streamMetrics.style.display = 'none';
                }
            });
        }

        // Adjust real-time interval on slider change
        if (intervalSlider) {
            intervalSlider.addEventListener('change', function () {
                if (realtimeToggle.checked) {
                    // Restart interval with new rate
                    clearInterval(realtimeTimer);
                    const interval = parseInt(this.value, 10);
                    realtimeTimer = setInterval(() => {
                        if (!isProcessingFrame && webcamStream) {
                            const b64Data = captureCurrentFrame();
                            if (b64Data) {
                                sendFrameForAnalysis(b64Data, true);
                            }
                        }
                    }, interval);
                }
            });
        }
    }

    function captureCurrentFrame() {
        if (!webcamVideo || webcamVideo.videoWidth === 0) return null;
        webcamCanvas.width = webcamVideo.videoWidth;
        webcamCanvas.height = webcamVideo.videoHeight;
        const ctx = webcamCanvas.getContext('2d');
        ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);
        return webcamCanvas.toDataURL('image/jpeg', 0.88);
    }

    function sendFrameForAnalysis(b64Data, isRealtime) {
        isProcessingFrame = true;
        const tStart = performance.now();

        const payload = {
            image_base64: b64Data,
            threshold_mild: thresholdMild ? thresholdMild.value : 10.0,
            threshold_moderate: thresholdMod ? thresholdMod.value : 30.0
        };

        fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        })
            .then(res => res.json())
            .then(data => {
                isProcessingFrame = false;
                if (!isRealtime) setLoadingState(false);

                if (data.success) {
                    renderAnalysisResults(data);

                    // Track FPS & latency in real-time mode
                    if (isRealtime) {
                        frameCount++;
                        const now = performance.now();
                        const elapsed = (now - lastFpsCalcTime) / 1000;
                        if (elapsed >= 1.0) {
                            const fps = (frameCount / elapsed).toFixed(1);
                            if (fpsCounter) fpsCounter.innerText = fps;
                            frameCount = 0;
                            lastFpsCalcTime = now;
                        }
                        if (latencyCounter) {
                            latencyCounter.innerText = `${Math.round(performance.now() - tStart)}ms`;
                        }
                    }
                } else if (!isRealtime) {
                    alert('Diagnosis failed: ' + (data.error || 'Unknown error'));
                }
            })
            .catch(err => {
                isProcessingFrame = false;
                if (!isRealtime) {
                    setLoadingState(false);
                    console.error('Frame error:', err);
                }
            });
    }

    // ==========================================
    // UI RENDERING & STAGE VISUALIZATION
    // ==========================================
    function setLoadingState(isLoading, message = 'Processing...') {
        if (!processingTimeBadge) return;
        if (isLoading) {
            processingTimeBadge.className = 'badge bg-warning text-dark';
            processingTimeBadge.innerHTML = `<i class="fa-solid fa-spinner fa-spin me-1"></i>${message}`;
            if (btnAnalyzeUpload) btnAnalyzeUpload.disabled = true;
        } else {
            if (btnAnalyzeUpload) btnAnalyzeUpload.disabled = false;
        }
    }

    function renderAnalysisResults(data) {
        if (!resultsPlaceholder || !resultsContent) return;

        // Switch visible view
        resultsPlaceholder.classList.add('d-none');
        resultsContent.classList.remove('d-none');

        // Latency Badge
        if (processingTimeBadge) {
            processingTimeBadge.className = 'badge bg-success';
            processingTimeBadge.innerHTML = `<i class="fa-solid fa-bolt me-1"></i>${data.performance.processing_time_ms} ms`;
        }

        // Classification
        const pred = data.prediction;
        if (resCropBadge) resCropBadge.innerText = pred.crop;
        if (resDiseaseName) resDiseaseName.innerText = pred.display_name;
        if (resConfidence) resConfidence.innerText = `${pred.confidence.toFixed(1)}% confidence`;

        // Pathogen Details
        const treat = data.treatment || {};
        if (resPathogen) {
            resPathogen.innerText = `${treat.scientific_name || 'Standard Pathogen'} (${treat.pathogen_type || 'Microbial'})`;
        }

        // Severity
        const sev = data.severity;
        if (resSeverityPct) resSeverityPct.innerText = `${sev.severity_pct.toFixed(1)}%`;
        if (resTotalPixels) resTotalPixels.innerText = (sev.total_leaf_pixels || 0).toLocaleString();
        if (resInfectedPixels) resInfectedPixels.innerText = (sev.infected_pixels || 0).toLocaleString();

        // Severity Level Badge & Bar
        if (resSeverityBadge) {
            const level = sev.severity_level || 'Healthy';
            resSeverityBadge.innerText = level;

            if (level === 'Healthy') {
                resSeverityBadge.className = 'badge badge-sev-healthy fs-6 px-3 py-2 rounded-pill';
                if (severityMeterBar) {
                    severityMeterBar.style.width = '2%';
                    severityMeterBar.className = 'severity-meter-fill bg-success';
                }
            } else if (level.includes('Mild')) {
                resSeverityBadge.className = 'badge badge-sev-mild fs-6 px-3 py-2 rounded-pill';
                if (severityMeterBar) {
                    severityMeterBar.style.width = Math.min(100, Math.max(5, sev.severity_pct)) + '%';
                    severityMeterBar.className = 'severity-meter-fill bg-warning';
                }
            } else if (level.includes('Moderate')) {
                resSeverityBadge.className = 'badge badge-sev-moderate fs-6 px-3 py-2 rounded-pill';
                if (severityMeterBar) {
                    severityMeterBar.style.width = Math.min(100, Math.max(5, sev.severity_pct)) + '%';
                    severityMeterBar.className = 'severity-meter-fill bg-orange';
                    severityMeterBar.style.backgroundColor = '#f97316';
                }
            } else {
                resSeverityBadge.className = 'badge badge-sev-severe fs-6 px-3 py-2 rounded-pill';
                if (severityMeterBar) {
                    severityMeterBar.style.width = Math.min(100, Math.max(5, sev.severity_pct)) + '%';
                    severityMeterBar.className = 'severity-meter-fill bg-danger';
                }
            }
        }

        // Image Previews
        if (resOrigImg && data.images.original) resOrigImg.src = data.images.original;
        if (resLocImg && data.images.localized) resLocImg.src = data.images.localized;

        // Full Report & Treatments Links
        if (btnFullReport && data.id) {
            btnFullReport.href = `/results/${data.id}`;
        }
        if (btnBrowseTreatments && pred.class) {
            btnBrowseTreatments.href = `/treatments?disease=${encodeURIComponent(pred.class)}`;
        }

        // Full Structured Treatment Recommendation Rendering
        const sevLevel = sev.severity_level || 'Healthy';
        if (resSeverityActionBadge) {
            resSeverityActionBadge.innerText = `${sevLevel} Tier`;
        }
        if (resSeverityAction) {
            const actions = treat.severity_actions || {};
            let actionText = actions['Healthy (0%)'] || 'Foliage appears healthy; continue routine crop scouting.';
            if (sevLevel.includes('Mild')) {
                actionText = actions['Mild (<10%)'] || actionText;
            } else if (sevLevel.includes('Moderate')) {
                actionText = actions['Moderate (10-30%)'] || actionText;
            } else if (sevLevel.includes('Severe')) {
                actionText = actions['Severe (>30%)'] || actionText;
            }
            resSeverityAction.innerText = actionText;
        }
        if (resSymptoms) {
            resSymptoms.innerText = treat.symptoms || 'No symptoms information available.';
        }
        if (resCauses) {
            resCauses.innerText = treat.causes || 'No cause information available.';
        }
        if (resManagementList) {
            resManagementList.innerHTML = '';
            (treat.management_practices || []).forEach(practice => {
                const li = document.createElement('li');
                li.className = 'mb-1';
                li.textContent = practice;
                resManagementList.appendChild(li);
            });
        }
        if (resPreventiveList) {
            resPreventiveList.innerHTML = '';
            (treat.preventive_measures || []).forEach(measure => {
                const li = document.createElement('li');
                li.className = 'mb-1';
                li.textContent = measure;
                resPreventiveList.appendChild(li);
            });
        }
        if (resTreatmentShort && treat.general_treatment_guidance) {
            resTreatmentShort.innerText = treat.general_treatment_guidance;
        }
        if (resDisclaimer && treat.disclaimer) {
            resDisclaimer.innerText = `* ${treat.disclaimer}`;
        }

        // Populate 8 Intermediate OpenCV Preprocessing Stages
        if (stagesContainer && data.images && data.images.intermediate_stages) {
            stagesContainer.innerHTML = '';
            const stages = data.images.intermediate_stages;
            const stageKeys = Object.keys(stages);

            stageKeys.forEach(k => {
                const item = stages[k];
                const col = document.createElement('div');
                col.className = 'col-6 col-md-3';
                col.innerHTML = `
                    <div class="stage-item">
                        <img src="${item.image_base64}" alt="${item.title}">
                        <div class="stage-title">${item.title}</div>
                        <div class="stage-desc">${item.description}</div>
                    </div>
                `;
                stagesContainer.appendChild(col);
            });
        }
    }
});

