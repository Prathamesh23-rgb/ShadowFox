// script.js
function animatePrice(finalPrice) {
    let current = 0;
    const duration = 1000;
    const frameRate = 30;
    const totalFrames = duration / frameRate;
    const increment = finalPrice / totalFrames;

    const interval = setInterval(() => {
        current += increment;
        if (current >= finalPrice) {
            current = finalPrice;
            clearInterval(interval);
        }
        document.getElementById('countUpPrice').innerText = current.toFixed(2);
    }, frameRate);
}
