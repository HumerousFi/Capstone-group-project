
document.addEventListener('DOMContentLoaded', () => {
    const textForm = document.getElementById('text-form');
    const imageForm = document.getElementById('image-form');
    const videoForm = document.getElementById('video-form');

    const textInput = document.getElementById('text-input');
    const imageInput = document.getElementById('image-input');
    const videoInput = document.getElementById('video-input');

    const textResult = document.getElementById('text-result');
    const imageResult = document.getElementById('image-result');
    const videoResult = document.getElementById('video-result');

    // Handle Text Detection
    textForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        textResult.textContent = 'Analyzing...';
        try {
            const response = await fetch('/detect/text', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json'
                },
                body: JSON.stringify({ text: textInput.value })
            });
            const result = await response.json();
            textResult.textContent = `Prediction: ${result.prediction}\nConfidence: ${result.confidence}`;
        } catch (error) {
            textResult.textContent = 'An error occurred.';
            console.error('Error:', error);
        }
    });

    // Handle Image Detection
    imageForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!imageInput.files.length) {
            imageResult.textContent = 'Please select an image file.';
            return;
        }
        imageResult.textContent = 'Analyzing...';
        const formData = new FormData();
        formData.append('file', imageInput.files[0]);

        try {
            const response = await fetch('/detect/image', {
                method: 'POST',
                body: formData
            });
            const result = await response.json();
            imageResult.textContent = `Prediction: ${result.prediction}\nConfidence: ${result.confidence}`;
        } catch (error) {
            imageResult.textContent = 'An error occurred.';
            console.error('Error:', error);
        }
    });

    // Handle Video Detection
    videoForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (!videoInput.files.length) {
            videoResult.textContent = 'Please select a video file.';
            return;
        }
        videoResult.textContent = 'Analyzing...';
        const formData = new FormData();
        formData.append('file', videoInput.files[0]);

        try {
            const response = await fetch('/detect/video', {
                method: 'POST',
                body: formData
            });
            const result = await response.json();
            videoResult.textContent = `Prediction: ${result.prediction}\nConfidence: ${result.confidence}`;
        } catch (error) {
            videoResult.textContent = 'An error occurred.';
            console.error('Error:', error);
        }
    });
});
