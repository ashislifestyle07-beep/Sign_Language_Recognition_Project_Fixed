(() => {
    const video = document.getElementById("webcam");
    const canvas = document.getElementById("captureCanvas");
    const overlay = document.getElementById("landmarkOverlay");
    const overlayContext = overlay.getContext("2d");
    const startBtn = document.getElementById("startCamera");
    const stopBtn = document.getElementById("stopCamera");
    const placeholder = document.getElementById("cameraPlaceholder");
    const statusBox = document.getElementById("cameraStatus");
    const word = document.getElementById("recognizedWord");
    const message = document.getElementById("predictionMessage");
    const confidence = document.getElementById("confidenceValue");
    const confidenceBar = document.getElementById("confidenceBar");
    const progressValue = document.getElementById("sequenceValue");
    const progressBar = document.getElementById("sequenceBar");
    const modelStatus = document.getElementById("modelStatus");
    const modelWarning = document.getElementById("modelWarning");
    const predictionStatus = document.getElementById("predictionStatus");

    let stream = null;
    let timer = null;
    let busy = false;
    const clientId = (window.crypto && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now());

    async function checkModel() {
        try {
            const response = await fetch("/api/status");
            const data = await response.json();
            const span = modelStatus.querySelector("span");
            if (data.model_ready) {
                modelStatus.classList.add("is-ready");
                span.textContent = "AI MODEL READY · " + data.labels.length + " LABELS";
                modelWarning.hidden = true;
            } else {
                modelStatus.classList.add("is-offline");
                span.textContent = "MODEL NOT TRAINED";
                modelWarning.hidden = false;
            }
        } catch {
            modelStatus.querySelector("span").textContent = "BACKEND UNAVAILABLE";
            modelWarning.hidden = false;
        }
    }

    async function startCamera() {
        try {
            stream = await navigator.mediaDevices.getUserMedia({
                video: {width: {ideal: 640}, height: {ideal: 480}, facingMode: "user"},
                audio: false
            });
            video.srcObject = stream;
            await video.play();
            overlay.width = video.videoWidth || 640;
            overlay.height = video.videoHeight || 480;
            placeholder.hidden = true;
            startBtn.disabled = true;
            stopBtn.disabled = false;
            statusBox.textContent = "Camera connected. Show one trained gesture to begin.";
            predictionStatus.textContent = "TRACKING INPUT";
            timer = setInterval(sendFrame, 300);
        } catch (error) {
            statusBox.textContent = "Camera access failed. Allow camera permission and close other apps using the webcam.";
        }
    }

    async function sendFrame() {
        if (!stream || busy || video.readyState < 2) return;
        busy = true;
        try {
            canvas.width = video.videoWidth;
            canvas.height = video.videoHeight;
            canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
            const response = await fetch("/api/predict", {
                method: "POST",
                headers: {"Content-Type": "application/json"},
                body: JSON.stringify({image: canvas.toDataURL("image/jpeg", 0.65), client_id: clientId})
            });
            const data = await response.json();
            if (typeof data.progress === "number") {
                progressValue.textContent = data.progress + " / 30";
                progressBar.style.width = (data.progress / 30 * 100) + "%";
            }
            drawLandmarks(data.landmarks || []);
            if (data.hand_detected === false) {
                message.textContent = data.message;
                predictionStatus.textContent = "HAND NOT DETECTED";
                progressValue.textContent = "0 / 30";
                progressBar.style.width = "0%";
            } else if (data.model_ready === false && data.hand_detected === true) {
                message.textContent = data.message;
                predictionStatus.textContent = "✓ HAND LANDMARKS DETECTED · TRAIN MODEL FOR WORDS";
            } else if (data.word) {
                word.textContent = data.word.replaceAll("_", " ");
                confidence.textContent = data.confidence + "%";
                confidenceBar.style.width = data.confidence + "%";
                message.textContent = data.saved ? "Gesture recognized and saved to history." : "Gesture recognized.";
                predictionStatus.textContent = "✓ RECOGNIZED";
            } else if (data.message) {
                message.textContent = data.message;
                predictionStatus.textContent = "ANALYZING";
                if (typeof data.confidence === "number") {
                    confidence.textContent = data.confidence + "%";
                    confidenceBar.style.width = data.confidence + "%";
                }
            }
        } catch (error) {
            message.textContent = "Could not reach the prediction service. Check that Flask is running.";
        } finally {
            busy = false;
        }
    }

    function drawLandmarks(points) {
        if (!overlay || !overlayContext) return;
        overlayContext.clearRect(0, 0, overlay.width, overlay.height);
        if (!points || points.length !== 21) return;
        const links = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
        overlayContext.lineWidth = Math.max(2, overlay.width / 320);
        overlayContext.strokeStyle = "rgba(72, 224, 190, 0.95)";
        overlayContext.fillStyle = "#b7fff0";
        links.forEach(([a,b]) => {
            overlayContext.beginPath();
            overlayContext.moveTo(points[a][0] * overlay.width, points[a][1] * overlay.height);
            overlayContext.lineTo(points[b][0] * overlay.width, points[b][1] * overlay.height);
            overlayContext.stroke();
        });
        points.forEach(([x,y]) => {
            overlayContext.beginPath();
            overlayContext.arc(x * overlay.width, y * overlay.height, Math.max(3, overlay.width / 150), 0, Math.PI * 2);
            overlayContext.fill();
        });
    }

    function stopCamera() {
        if (timer) clearInterval(timer);
        timer = null;
        if (stream) stream.getTracks().forEach(track => track.stop());
        stream = null;
        video.srcObject = null;
        if (overlayContext) overlayContext.clearRect(0, 0, overlay.width, overlay.height);
        placeholder.hidden = false;
        startBtn.disabled = false;
        stopBtn.disabled = true;
        statusBox.textContent = "Camera stopped. Start it again whenever you're ready.";
        word.textContent = "—";
        message.textContent = "Waiting for camera input.";
        confidence.textContent = "0%";
        confidenceBar.style.width = "0%";
        progressValue.textContent = "0 / 30";
        progressBar.style.width = "0%";
        predictionStatus.textContent = "READY WHEN YOU ARE";
    }

    startBtn.addEventListener("click", startCamera);
    stopBtn.addEventListener("click", stopCamera);
    window.addEventListener("beforeunload", stopCamera);
    checkModel();
})();
