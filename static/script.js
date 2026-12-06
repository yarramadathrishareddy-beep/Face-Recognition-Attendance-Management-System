
const video = document.getElementById("video");

// Start webcam
if (video) {
    navigator.mediaDevices.getUserMedia({
        video: true,
        audio: false
    })
    .then(function(stream) {
        video.srcObject = stream;

        if (document.getElementById("recognitionResult")) {
            setTimeout(recognizeLoop, 1000);
        }
    })
    .catch(function(error) {
        const message = document.getElementById("message") ||
                        document.getElementById("recognitionResult");

        if (message) {
            message.innerText = "Please allow webcam permission.";
        }

        console.error(error);
    });
}


// Capture student photo
async function capturePhoto() {

    const studentId = document.getElementById("student_id").value.trim();
    const studentName = document.getElementById("student_name").value.trim();
    const canvas = document.getElementById("canvas");
    const message = document.getElementById("message");

    if (!studentId || !studentName) {
        message.innerText = "Enter Student ID and Name.";
        return;
    }

    if (!video || !video.srcObject || video.videoWidth === 0) {
        message.innerText = "Webcam is not ready.";
        return;
    }

    const context = canvas.getContext("2d");

    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    const image = canvas.toDataURL("image/jpeg");

    try {
        const response = await fetch("/capture-face", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                student_id: studentId,
                name: studentName,
                image: image
            })
        });

        const result = await response.json();
        message.innerText = result.message;

    } catch (error) {
        message.innerText = "Unable to save photo.";
    }
}


// Live face recognition
async function recognizeLoop() {

    const result = document.getElementById("recognitionResult");
    const canvas = document.getElementById("canvas");

    if (!result || !video || !video.srcObject) {
        return;
    }

    if (video.videoWidth > 0) {

        const context = canvas.getContext("2d");

        context.drawImage(
            video, 0, 0, canvas.width, canvas.height
        );

        const image = canvas.toDataURL("image/jpeg");

        try {
            const response = await fetch("/recognize", {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    image: image
                })
            });

            const data = await response.json();
            result.innerText = data.message;

        } catch (error) {
            result.innerText = "Recognition error.";
        }
    }

    setTimeout(recognizeLoop, 1500);
}
