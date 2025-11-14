// Typed Welcome Text Animation
const welcomeText = "Welcome to Brain Tumor Detection Application";
const welcomeElement = document.getElementById('welcome-text');

let index = 0;

function typeWelcome() {
    if (index < welcomeText.length) {
        welcomeElement.innerHTML += welcomeText.charAt(index);
        index++;
        setTimeout(typeWelcome, 100);  // Delay between each letter
    } else {
        // Show modal after typing finishes
        setTimeout(() => {
            document.getElementById('upload-modal').style.display = 'block';
        }, 500);
    }
}

// Start typing animation on load
window.onload = function() {
    typeWelcome();
};