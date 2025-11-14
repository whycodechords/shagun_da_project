/**
 * Starts a typewriter effect on a given element.
 * @param {string} elementId - The ID of the element to apply the effect to.
 * @param {string} text - The text to type out.
 */
function startTypewriter(elementId, text) {
    const element = document.getElementById(elementId);
    if (!element) return;

    let i = 0;
    element.innerHTML = ''; // Clear existing text
    
    function type() {
        if (i < text.length) {
            element.innerHTML += text.charAt(i);
            i++;
            setTimeout(type, 80); // Adjust typing speed (milliseconds)
        }
    }
    type();
}


/**
 * Attaches event listeners to the LIME and SHAP buttons.
 * @param {string} originalImagePath - The server-side path to the uploaded image.
 */
function attachXaiListeners(originalImagePath) {
    const btnLime = document.getElementById('btn-lime');
    const btnShap = document.getElementById('btn-shap');
    const loader = document.getElementById('loader');
    const progressBar = document.getElementById('progress-bar-inner');
    const outputDiv = document.getElementById('explanation-output');

    if (btnLime) {
        btnLime.addEventListener('click', () => {
            runExplanation('lime', originalImagePath);
        });
    }

    if (btnShap) {
        btnShap.addEventListener('click', () => {
            runExplanation('shap', originalImagePath);
        });
    }

    /**
     * Handles the AJAX request for generating an explanation.
     * @param {string} type - 'lime' or 'shap'.
     * @param {string} imagePath - The server path for the image.
     */
    async function runExplanation(type, imagePath) {
        // Disable buttons
        btnLime.disabled = true;
        btnShap.disabled = true;

        // Show loader and start fake progress
        loader.style.display = 'block';
        outputDiv.innerHTML = '';
        let progress = 0;
        const interval = setInterval(() => {
            progress += Math.floor(Math.random() * 5) + 1;
            if (progress >= 99) {
                clearInterval(interval);
                progress = 99;
            }
            progressBar.style.width = progress + '%';
            progressBar.textContent = progress + '%';
        }, 300);

        try {
            // Send request to backend
            const response = await fetch('/explain', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    type: type,
                    image_path: imagePath
                }),
            });

            // Stop progress bar
            clearInterval(interval);
            progressBar.style.width = '100%';
            progressBar.textContent = '100%';

            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error || 'Failed to generate explanation');
            }

            const data = await response.json();
            
            // Display the image
            const img = document.createElement('img');
            img.src = data.explanation_image_url;
            img.alt = `${type.toUpperCase()} Explanation`;
            outputDiv.appendChild(img);

            // Hide loader after a short delay
            setTimeout(() => {
                loader.style.display = 'none';
                progressBar.style.width = '0%';
                progressBar.textContent = '0%';
            }, 500);

        } catch (error) {
            console.error('Error:', error);
            outputDiv.innerHTML = `<p style="color: var(--secondary-color);">Error: ${error.message}</p>`;
            loader.style.display = 'none';
        } finally {
            // Re-enable buttons
            btnLime.disabled = false;
            btnShap.disabled = false;
        }
    }
}