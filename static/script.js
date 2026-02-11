async function postData(url = '', data = {}) {
    const response = await fetch(url, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json'
        },
        body: JSON.stringify(data)
    });
    return response.json();
}

async function getRecommendations() {
    const title = document.getElementById('movieInput').value;
    const resultDiv = document.getElementById('recResults');

    if (!title) return;

    resultDiv.innerHTML = '<p>Searching...</p>';

    try {
        const data = await postData('/recommend', { title });

        if (data.error) {
            resultDiv.innerHTML = `<p style="color: red">${data.error}</p>`;
        } else {
            let html = `<p>Because you liked <strong>${data.title}</strong>:</p>`;
            data.recommendations.forEach(rec => {
                html += `<div class="movie-tag" title="${rec.overview}">${rec.title}</div>`;
            });
            resultDiv.innerHTML = html;
        }
    } catch (e) {
        resultDiv.innerHTML = '<p>Error connecting to server.</p>';
    }
}

async function getMoodRecs() {
    const text = document.getElementById('moodInput').value;
    const resultDiv = document.getElementById('moodResults');

    if (!text) return;

    resultDiv.innerHTML = '<p>Analyzing vibes...</p>';

    try {
        const data = await postData('/mood_recommend', { text });

        let html = `<p>Mood detected: <strong>${data.mood}</strong></p>`;
        data.recommendations.forEach(rec => {
            html += `<span class="movie-tag">${rec.title}</span>`;
        });
        resultDiv.innerHTML = html;
    } catch (e) {
        resultDiv.innerHTML = '<p>Error analyzing mood.</p>';
    }
}

async function getActorRecs() {
    const actor = document.getElementById('actorInput').value;
    const resultDiv = document.getElementById('actorResults');

    if (!actor) return;

    resultDiv.innerHTML = '<p>Finding stars...</p>';

    try {
        const data = await postData('/actor_recommend', { actor });

        if (data.recommendations.length === 0) {
            resultDiv.innerHTML = '<p>No movies found for this actor.</p>';
        } else {
            let html = '';
            data.recommendations.forEach(rec => {
                html += `<span class="movie-tag">${rec.title}</span>`;
            });
            resultDiv.innerHTML = html;
        }
    } catch (e) {
        resultDiv.innerHTML = '<p>Error fetching data.</p>';
    }
}

async function predictSuccess() {
    const budget = document.getElementById('predBudget').value;
    const genres = document.getElementById('predGenres').value;
    const cast = document.getElementById('predCast').value;
    const date = document.getElementById('predDate').value;

    const resultDiv = document.getElementById('predResult');

    resultDiv.innerHTML = '<span style="font-size: 1rem">Calculating probability...</span>';

    try {
        const data = await postData('/predict', {
            budget, genres, cast, release_date: date
        });

        const color = data.result === 'HIT' ? '#4ade80' : '#f87171';
        resultDiv.innerHTML = `<span style="color: ${color}">${data.result}</span> <span style="font-size: 1rem">(${(data.probability * 100).toFixed(1)}%)</span>`;

    } catch (e) {
        resultDiv.innerHTML = '<p>Error.</p>';
    }
}

async function sendChat() {
    const input = document.getElementById('chatInput');
    const window = document.getElementById('chatWindow');
    const q = input.value;

    if (!q) return;

    // Add User Message
    window.innerHTML += `<div class="message user">${q}</div>`;
    input.value = '';
    window.scrollTop = window.scrollHeight;

    // Add Loading
    const loadingId = 'load-' + Date.now();
    window.innerHTML += `<div class="message bot" id="${loadingId}">Thinking...</div>`;

    try {
        const data = await postData('/chat', { question: q });

        const loader = document.getElementById(loadingId);
        if (data.movie) {
            loader.innerHTML = `<strong>(${data.movie})</strong>: ${data.answer}`;
        } else {
            loader.innerHTML = data.answer || "I'm not sure.";
        }
    } catch (e) {
        document.getElementById(loadingId).innerText = "Error: " + e;
    }

    window.scrollTop = window.scrollHeight;
}
